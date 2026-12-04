/* Chapter 4, part a: simulations for sections 4.1, 4.3, 4.4 and 4.7 (k-NN).
     Widgets.c4lsq      least squares: your line (sliders) against the closed-form line, residuals as squares
     Widgets.c4sigmoid  one-feature logistic regression: sliders for w and b, threshold and log loss
     Widgets.c4softmax  three logits -> softmax probabilities, with temperature
     Widgets.c4metrics  two score distributions, a threshold, confusion matrix, ROC / PR curve
     Widgets.c4knn      k-nearest neighbors in 2-D: decision regions, neighbors of a query, voting
   The math is in plain functions collected in C4A (also exported for Node tests). Nothing at the top
   level touches the document. Colors are read from CSS tokens at draw time; sizes are in em. */
(function () {
  'use strict';
  const root = typeof window !== 'undefined' ? window : globalThis;
  const W = (root.Widgets = root.Widgets || {});

  /* ======================= pure logic (no DOM) ======================= */
  function mulberry32(a) {
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  const gaussFrom = r => () => {
    const u = 1 - r(), v = r();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  };
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const sigmoid = z => 1 / (1 + Math.exp(-z));

  // ---- 4.1 least squares for y ≈ w x + b ----
  function mse(xs, ys, w, b) {
    let s = 0;
    for (let i = 0; i < xs.length; i++) { const r = w * xs[i] + b - ys[i]; s += r * r; }
    return s / xs.length;
  }
  function lsqFit(xs, ys) {
    const n = xs.length;
    let mx = 0, my = 0;
    for (let i = 0; i < n; i++) { mx += xs[i]; my += ys[i]; }
    mx /= n; my /= n;
    let sxx = 0, sxy = 0;
    for (let i = 0; i < n; i++) { const dx = xs[i] - mx; sxx += dx * dx; sxy += dx * (ys[i] - my); }
    const w = sxx > 1e-12 ? sxy / sxx : 0, b = my - w * mx;
    return { w, b, mse: mse(xs, ys, w, b) };
  }

  // ---- 4.3 one-feature logistic regression; pts = [{x, c}] with c in {0, 1} ----
  function logLoss1d(pts, w, b) {
    let L = 0;
    for (const p of pts) {
      const s = p.c ? -(w * p.x + b) : (w * p.x + b);      // loss = log(1 + e^s), computed stably
      L += s > 30 ? s : Math.log1p(Math.exp(s));
    }
    return L / pts.length;
  }
  function logGrad1d(pts, w, b) {
    let gw = 0, gb = 0;
    for (const p of pts) { const e = sigmoid(w * p.x + b) - p.c; gw += e * p.x; gb += e; }
    return [gw / pts.length, gb / pts.length];
  }
  function logAcc1d(pts, w, b) {
    let ok = 0;
    for (const p of pts) if ((w * p.x + b >= 0) === (p.c === 1)) ok++;
    return ok / pts.length;
  }
  // Newton's method; converges in a few steps when the classes overlap
  function logFit1d(pts) {
    let w = 0, b = 0;
    for (let it = 0; it < 60; it++) {
      let gw = 0, gb = 0, hww = 0, hwb = 0, hbb = 0;
      for (const p of pts) {
        const s = sigmoid(w * p.x + b), e = s - p.c, v = s * (1 - s);
        gw += e * p.x; gb += e; hww += v * p.x * p.x; hwb += v * p.x; hbb += v;
      }
      const det = hww * hbb - hwb * hwb;
      if (!(Math.abs(det) > 1e-12)) break;
      const dw = (hbb * gw - hwb * gb) / det, db = (hww * gb - hwb * gw) / det;
      w -= dw; b -= db;
      if (Math.abs(dw) + Math.abs(db) < 1e-10 || Math.abs(w) > 1e3) break;
    }
    return { w, b, loss: logLoss1d(pts, w, b) };
  }
  function points1d() {
    const g = gaussFrom(mulberry32(3)), pts = [];
    for (let i = 0; i < 24; i++) {
      const c = i % 2;
      pts.push({ x: clamp((c ? 1.1 : -1.1) + 1.4 * g(), -4.6, 4.6), c });
    }
    return pts;
  }

  // ---- 4.3 softmax with temperature ----
  function softmax(z, T) {
    T = T || 1;
    const m = Math.max.apply(null, z), e = z.map(v => Math.exp((v - m) / T));
    const s = e.reduce((a, b) => a + b, 0);
    return e.map(v => v / s);
  }

  // ---- 4.4 two unit-variance normal score distributions: negatives N(0,1), positives N(d,1) ----
  function erf(x) {                                   // Abramowitz and Stegun 7.1.26, |error| < 1.5e-7
    const s = x < 0 ? -1 : 1, a = Math.abs(x), t = 1 / (1 + 0.3275911 * a);
    const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-a * a);
    return s * y;
  }
  const Phi = x => 0.5 * (1 + erf(x / Math.SQRT2));
  const pdf = x => Math.exp(-0.5 * x * x) / Math.sqrt(2 * Math.PI);
  function rates(c) {
    const div = (a, b) => (b > 0 ? a / b : NaN), n = c.tp + c.fn + c.fp + c.tn;
    c.n = n;
    c.acc = div(c.tp + c.tn, n);
    c.prec = div(c.tp, c.tp + c.fp);
    c.rec = div(c.tp, c.tp + c.fn);
    c.fpr = div(c.fp, c.fp + c.tn);
    c.f1 = c.tp + c.fp > 0 ? div(2 * c.tp, 2 * c.tp + c.fp + c.fn) : NaN;
    return c;
  }
  // expected counts for n examples, a fraction prev of them positive, threshold t
  function confusion(o) {
    const P = Math.round(o.n * o.prev), N = o.n - P;
    const tp = Math.round(P * (1 - Phi(o.t - o.d))), fp = Math.round(N * (1 - Phi(o.t)));
    return rates({ tp, fn: P - tp, fp, tn: N - fp });
  }
  const rocPoint = (d, t) => [1 - Phi(t), 1 - Phi(t - d)];           // [FPR, TPR]
  const aucOf = d => Phi(d / Math.SQRT2);
  function prPoint(d, t, prev) {                                      // [recall, precision]
    const tpr = 1 - Phi(t - d), fpr = 1 - Phi(t), den = prev * tpr + (1 - prev) * fpr;
    return [tpr, den > 1e-12 ? prev * tpr / den : 1];
  }

  // ---- 4.7 k-nearest neighbors on 2-D points; pts = [{x, y, c}] with c in {0, 1} ----
  function moons(n, noise, seed) {
    const r = mulberry32(seed), g = gaussFrom(r), pts = [];
    for (let i = 0; i < n; i++) {
      const c = i % 2, a = Math.PI * r();
      const x = c ? 1 - Math.cos(a) : Math.cos(a), y = c ? 0.5 - Math.sin(a) : Math.sin(a);
      pts.push({ x: x + noise * g(), y: y + noise * g(), c });
    }
    return pts;
  }
  const dist = (metric, dx, dy) => (metric === 'manhattan' ? Math.abs(dx) + Math.abs(dy) : Math.sqrt(dx * dx + dy * dy));
  // k nearest points to (qx, qy). skip = index to leave out (for leave-one-out), or -1.
  // Ties in distance keep the earlier index. A tied vote goes to the class of the nearest neighbor.
  function knn(pts, qx, qy, k, metric, weighted, skip) {
    const best = [];
    for (let i = 0; i < pts.length; i++) {
      if (i === skip) continue;
      const d = dist(metric, pts[i].x - qx, pts[i].y - qy);
      if (best.length < k || d < best[best.length - 1].d) {
        let j = best.length;
        while (j > 0 && best[j - 1].d > d) j--;
        best.splice(j, 0, { i, d });
        if (best.length > k) best.pop();
      }
    }
    const votes = [0, 0];
    for (const nb of best) votes[pts[nb.i].c] += weighted ? 1 / (nb.d + 1e-6) : 1;
    let label = votes[1] > votes[0] ? 1 : 0;
    if (votes[0] === votes[1] && best.length) label = pts[best[0].i].c;
    return { nb: best, votes, label, radius: best.length ? best[best.length - 1].d : 0 };
  }
  function knnAccuracy(pts, k, metric, weighted, leaveOut) {
    let ok = 0;
    for (let i = 0; i < pts.length; i++) {
      if (knn(pts, pts[i].x, pts[i].y, k, metric, weighted, leaveOut ? i : -1).label === pts[i].c) ok++;
    }
    return pts.length ? ok / pts.length : NaN;
  }

  const C4A = {
    mulberry32, gaussFrom, clamp, sigmoid, mse, lsqFit, logLoss1d, logGrad1d, logAcc1d, logFit1d, points1d,
    softmax, erf, Phi, pdf, rates, confusion, rocPoint, aucOf, prPoint, moons, dist, knn, knnAccuracy
  };
  root.C4A = C4A;
  if (typeof module !== 'undefined' && module.exports) module.exports = C4A;

  /* ======================= DOM helpers ======================= */
  const CSS = `
.c4a canvas { outline: 1px solid var(--line); outline-offset: -1px; background: var(--surface); }
.c4a canvas.c4a-drag { touch-action: none; }
.c4a .bench-h b { flex: 0 1 auto; min-width: 0; }
.c4a .metrics b { display: block; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.c4a-seg { display: flex; border: 1px solid var(--line); border-radius: 6px; overflow: hidden; }
.c4a-seg button { flex: 1 1 0; min-width: 0; font: 600 .8em/1.2 var(--ui); padding: .55em .3em; border: 0; background: var(--surface); color: var(--ink); cursor: pointer; }
.c4a-seg button + button { border-left: 1px solid var(--line); }
.c4a-seg button[aria-pressed="true"] { background: var(--maroon); color: var(--on-maroon); }
.c4a-note { font: 400 .8em/1.45 var(--ui); color: var(--ink-2); }
.c4a-note b { color: var(--ink); }
.c4a-check { display: flex; gap: .5em; align-items: center; font: 600 .82em var(--ui); cursor: pointer; }
.c4a-check input { accent-color: var(--maroon); width: 1.1em; height: 1.1em; margin: 0; }
.c4a-two { display: grid; grid-template-columns: minmax(0, .8fr) minmax(0, 1fr); gap: .8em; margin-top: .6em; align-items: start; }
.c4a-two .panel { gap: .45em; }
.c4a-grid2 { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: .5em .9em; }
.c4a-cm { display: grid; grid-template-columns: auto minmax(0, 1fr) minmax(0, 1fr); gap: .3em; font: 600 .74em/1.25 var(--ui); }
.c4a-cm > span { color: var(--ink-2); align-self: center; }
.c4a-cm > div { border-radius: 5px; padding: .35em .55em; display: flex; justify-content: space-between; align-items: baseline; gap: .4em; }
.c4a-cm i { font-style: normal; color: var(--ink-2); }
.c4a-cm b { font: 600 1.3em var(--mono); font-variant-numeric: tabular-nums; }
.c4a-ok { background: color-mix(in srgb, var(--good) 16%, var(--surface)); }
.c4a-err { background: color-mix(in srgb, var(--warn) 20%, var(--surface)); }
`;
  function injectCSS() {
    if (document.getElementById('c4a-css')) return;
    const s = document.createElement('style');
    s.id = 'c4a-css'; s.textContent = CSS;
    document.head.appendChild(s);
  }
  const h = html => { const t = document.createElement('template'); t.innerHTML = html.trim(); return t.content.firstChild; };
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
  const rgba = (c, a) => { const v = Array.isArray(c) ? c : rgb(c); return `rgba(${v[0] | 0},${v[1] | 0},${v[2] | 0},${a})`; };
  const mix = (p, q, t) => [p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t, p[2] + (q[2] - p[2]) * t];
  function theme() {
    const t = {
      ink: css('--ink'), ink2: css('--ink-2'), line: css('--line'), sunk: css('--sunk'), surface: css('--surface'),
      a: css('--maroon-ink'), b: css('--ink-blue'), good: css('--good'), warn: css('--warn'), font: css('--ui') || 'sans-serif'
    };
    t.A = rgb(t.a); t.B = rgb(t.b); t.S = rgb(t.surface); t.G = rgb(t.good);
    return t;
  }
  const reduced = () => document.documentElement.classList.contains('printing') || !!(root.matchMedia && root.matchMedia('(prefers-reduced-motion: reduce)').matches);   // nothing starts to animate while printing
  const inking = () => !!(root.Ink && root.Ink.tool);
  let uid = 0;

  // Size a canvas: width 100%, height = width / ratio, capped at capEm (capSlide in slide mode) so the
  // widget fits a slide. The height is set in em: the slide auto-fit shrinks the unit's font size, and
  // the canvas must shrink with it. Returns null when the canvas is hidden, so callers skip drawing.
  const inSlides = () => document.documentElement.classList.contains('slides');
  function fit(cv, ratio, capEm, capSlide) {
    if (!cv.offsetParent) return null;
    const w = cv.clientWidth;
    if (!w) return null;
    const fs = parseFloat(getComputedStyle(cv).fontSize) || 16;
    const cap = (capSlide && inSlides() ? capSlide : capEm) || 19;
    const hh = Math.max(40, Math.round(Math.min(w / ratio, fs * cap)));
    cv.style.height = (hh / fs).toFixed(3) + 'em';
    const dpr = Math.min(2, root.devicePixelRatio || 1);
    const PW = Math.round(w * dpr), PH = Math.round(hh * dpr);
    if (cv.width !== PW || cv.height !== PH) { cv.width = PW; cv.height = PH; }
    const ctx = cv.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, hh);
    return { ctx, w, h: hh, dpr, fs };
  }
  // Axis-aligned plot area: world box b = [x0, x1, y0, y1], padding in px.
  function plot(A, b, pad) {
    const pw = A.w - pad.l - pad.r, ph = A.h - pad.t - pad.b;
    return {
      b, pad, sx: pw / (b[1] - b[0]), sy: ph / (b[3] - b[2]),
      X: x => pad.l + (x - b[0]) / (b[1] - b[0]) * pw,
      Y: y => pad.t + (1 - (y - b[2]) / (b[3] - b[2])) * ph,
      ix: px => b[0] + (px - pad.l) / pw * (b[1] - b[0]),
      iy: py => b[2] + (1 - (py - pad.t) / ph) * (b[3] - b[2])
    };
  }
  // Isotropic map: the world box is fitted inside the canvas, so circles stay circles.
  function iso(w, hh, b) {
    const s = Math.min(w / (b[1] - b[0]), hh / (b[3] - b[2]));
    const cx = (b[0] + b[1]) / 2, cy = (b[2] + b[3]) / 2;
    return {
      s, X: x => w / 2 + (x - cx) * s, Y: y => hh / 2 - (y - cy) * s,
      inv: (px, py) => [cx + (px - w / 2) / s, cy - (py - hh / 2) / s],
      box: [cx - w / 2 / s, cx + w / 2 / s, cy - hh / 2 / s, cy + hh / 2 / s]
    };
  }
  const tick = v => (Math.abs(v - Math.round(v)) < 1e-9 ? String(Math.round(v)) : String(+v.toFixed(2)));
  function axes(A, m, t, o) {
    const c = A.ctx, b = m.b;
    c.save();
    c.font = `600 ${Math.round(A.fs * 0.66)}px ${t.font}`;
    c.lineWidth = 1;
    (o.yt || []).forEach(v => {
      const y = Math.round(m.Y(v)) + 0.5;
      c.strokeStyle = t.line; c.beginPath(); c.moveTo(m.X(b[0]), y); c.lineTo(m.X(b[1]), y); c.stroke();
      c.fillStyle = t.ink2; c.textAlign = 'right'; c.textBaseline = 'middle'; c.fillText(tick(v), m.X(b[0]) - 5, y);
    });
    (o.xt || []).forEach(v => {
      const x = Math.round(m.X(v)) + 0.5;
      c.strokeStyle = t.ink2; c.beginPath(); c.moveTo(x, m.Y(b[2])); c.lineTo(x, m.Y(b[2]) + 4); c.stroke();
      c.fillStyle = t.ink2; c.textAlign = 'center'; c.textBaseline = 'top'; c.fillText(tick(v), x, m.Y(b[2]) + 6);
    });
    c.strokeStyle = t.ink2;
    c.beginPath(); c.moveTo(m.X(b[0]) + 0.5, m.Y(b[3])); c.lineTo(m.X(b[0]) + 0.5, m.Y(b[2]) + 0.5); c.lineTo(m.X(b[1]), m.Y(b[2]) + 0.5); c.stroke();
    c.fillStyle = t.ink2;
    if (o.xl) { c.textAlign = 'right'; c.textBaseline = 'bottom'; c.fillText(o.xl, m.X(b[1]) - 2, m.Y(b[2]) - 4); }
    if (o.yl) { c.textAlign = 'left'; c.textBaseline = 'top'; c.fillText(o.yl, m.X(b[0]) + 6, m.Y(b[3]) + 1); }
    c.restore();
  }
  function dot(c, x, y, r, fill, stroke, lw) {
    c.beginPath(); c.arc(x, y, r, 0, 2 * Math.PI);
    c.fillStyle = fill; c.fill();
    if (stroke) { c.lineWidth = lw || 1.5; c.strokeStyle = stroke; c.stroke(); }
  }
  // text with a soft halo so it reads over shading
  function label(A, t, text, x, y, color, align, base) {
    const c = A.ctx;
    c.save();
    c.font = `600 ${Math.round(A.fs * 0.7)}px ${t.font}`;
    c.textAlign = align || 'left'; c.textBaseline = base || 'middle';
    c.lineWidth = 3; c.lineJoin = 'round'; c.strokeStyle = rgba(t.S, 0.85); c.strokeText(text, x, y);
    c.fillStyle = color; c.fillText(text, x, y);
    c.restore();
  }
  function shell(el, name, fallback) {
    injectCSS();
    const id = name + (++uid);
    el.classList.add('c4a');
    el.innerHTML = `<div class="bench-h"><b></b><span class="stable ok" aria-live="polite"></span></div><div class="bench-b"><div class="c4a-vis"></div><div class="panel"></div></div>`;
    el.querySelector('.bench-h b').textContent = el.dataset.title || fallback;
    return { id, vis: el.querySelector('.c4a-vis'), panel: el.querySelector('.panel'), status: el.querySelector('.stable') };
  }
  function slider(panel, id, text, o, onInput) {
    const box = h(`<div class="ctl"><div class="r"><label for="${id}">${text}</label><output for="${id}"></output></div><input id="${id}" type="range" min="${o.min}" max="${o.max}" step="${o.step}" value="${o.value}"></div>`);
    const inp = box.querySelector('input'), out = box.querySelector('output');
    const show = v => { out.textContent = o.fmt(v == null ? +inp.value : v); };
    inp.addEventListener('input', () => { show(); onInput(+inp.value); });
    show();
    panel.appendChild(box);
    return { inp, show, set(v) { inp.value = v; show(v); } };
  }
  // segmented control: opts = [[key, text], ...]
  function seg(panel, id, name, opts, cur, onPick) {
    const box = h(`<div class="c4a-seg" role="group" aria-label="${name}">` + opts.map((o, i) => `<button type="button" id="${id}-${i}" data-k="${o[0]}" aria-pressed="${o[0] === cur}">${o[1]}</button>`).join('') + '</div>');
    const bs = [...box.querySelectorAll('button')];
    const set = k => bs.forEach(b => b.setAttribute('aria-pressed', String(b.dataset.k === k)));
    bs.forEach(b => b.addEventListener('click', () => { set(b.dataset.k); onPick(b.dataset.k); }));
    panel.appendChild(box);
    return { set };
  }
  function checkbox(panel, id, text, checked, onChange) {
    const lab = h(`<label class="c4a-check" for="${id}"><input type="checkbox" id="${id}"${checked ? ' checked' : ''}> ${text}</label>`);
    lab.querySelector('input').addEventListener('change', e => onChange(e.target.checked));
    panel.appendChild(lab);
  }
  function metrics(panel, labels) {
    const box = h('<div class="metrics">' + labels.map(l => `<div><span>${l}</span><b>–</b></div>`).join('') + '</div>');
    panel.appendChild(box);
    return [...box.querySelectorAll('b')];
  }
  function watch(el, fn) {
    if (!root.ResizeObserver) return { disconnect() {} };
    let last = -1;
    const ro = new ResizeObserver(() => { const w = el.clientWidth; if (w !== last) { last = w; fn(); } });
    ro.observe(el);
    return ro;
  }
  const pos = (cv, e) => { const r = cv.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
  const num = (v, d) => (isFinite(v) ? v.toFixed(d) : '–');
  const pct = v => (isFinite(v) ? (100 * v).toFixed(1) + '%' : '–');

  /* ======================= 4.1 least squares ======================= */
  W.c4lsq = function (el) {
    const ui = shell(el, 'c4lsq', 'Least squares');
    const D = root.GD.data, BOX = [-0.2, 4.4, -0.8, 8.4];
    let xs = D.x.slice(), ys = D.y.slice(), m = null, dragI = -1, dead = false;
    const S = { mode: 'mine', w: 1, b: 2, squares: true };
    const cv = h('<canvas class="c4a-drag" aria-label="Scatter plot of the data with a fitted line and the squared residuals; drag a point to move it"></canvas>');
    ui.vis.appendChild(cv);
    const modeSeg = seg(ui.panel, ui.id + 'm', 'Which line to show', [['mine', 'My line'], ['ls', 'Least-squares line']], S.mode, k => { S.mode = k; draw(); });
    const mine = () => { if (S.mode !== 'mine') { S.mode = 'mine'; modeSeg.set('mine'); } draw(); };
    slider(ui.panel, ui.id + 'w', 'Slope w', { min: -1, max: 4, step: 0.01, value: S.w, fmt: v => v.toFixed(2) }, v => { S.w = v; mine(); });
    slider(ui.panel, ui.id + 'b', 'Intercept b', { min: -3, max: 5, step: 0.01, value: S.b, fmt: v => v.toFixed(2) }, v => { S.b = v; mine(); });
    checkbox(ui.panel, ui.id + 's', 'Draw the squared residuals', true, v => { S.squares = v; draw(); });
    const M = metrics(ui.panel, ['My MSE', 'Least-sq. MSE', 'Gap']);
    const eq = h('<div class="liveeq"></div>');
    ui.panel.appendChild(eq);
    const row = h(`<div class="btns"><button type="button" class="btn" id="${ui.id}r">Reset points</button></div>`);
    ui.panel.appendChild(row);
    ui.panel.appendChild(h('<div class="c4a-note notes-only">Drag any point. Each square has the residual as its side, so its area is that point\'s squared error. The MSE is the average area.</div>'));
    row.querySelector('button').addEventListener('click', () => { xs = D.x.slice(); ys = D.y.slice(); draw(); });

    function draw() {
      if (dead) return;
      const ls = lsqFit(xs, ys), my = mse(xs, ys, S.w, S.b), gap = my - ls.mse;
      const cur = S.mode === 'ls' ? ls : S;
      M[0].textContent = num(my, 4); M[1].textContent = num(ls.mse, 4); M[2].textContent = num(Math.max(0, gap), 4);
      eq.innerHTML = `shown: ŷ = <b>${cur.w.toFixed(3)}</b>·x ${cur.b < 0 ? '−' : '+'} <b>${Math.abs(cur.b).toFixed(3)}</b>`;
      ui.status.className = 'stable ' + (S.mode === 'ls' || gap < 5e-4 ? 'ok' : 'bad');
      ui.status.textContent = S.mode === 'ls' ? 'Closed form: no (w, b) has a smaller MSE'
        : gap < 5e-4 ? 'You have reached the least-squares line' : `Your MSE is ${gap.toFixed(4)} above the minimum`;
      const A = fit(cv, 1.45, 19, 16);
      if (!A) return;
      const t = theme(), c = A.ctx, col = S.mode === 'ls' ? t.b : t.a;
      m = plot(A, BOX, { l: A.fs * 1.9, r: A.fs * 0.5, t: A.fs * 0.5, b: A.fs * 1.5 });
      axes(A, m, t, { xt: [0, 1, 2, 3, 4], yt: [0, 2, 4, 6, 8], xl: 'x', yl: 'y' });
      c.save();
      c.beginPath(); c.rect(m.X(BOX[0]), m.Y(BOX[3]), m.X(BOX[1]) - m.X(BOX[0]), m.Y(BOX[2]) - m.Y(BOX[3])); c.clip();
      if (S.squares) {
        c.fillStyle = rgba(col, 0.12); c.strokeStyle = rgba(col, 0.55); c.lineWidth = 1;
        for (let i = 0; i < xs.length; i++) {
          const yh = cur.w * xs[i] + cur.b, side = Math.abs(yh - ys[i]) * m.sy;
          const dir = (ys[i] > yh) === (cur.w >= 0) ? -1 : 1;           // grow away from the line
          const x0 = m.X(xs[i]), y0 = Math.min(m.Y(ys[i]), m.Y(yh));
          c.beginPath(); c.rect(dir < 0 ? x0 - side : x0, y0, side, side); c.fill(); c.stroke();
        }
      }
      c.strokeStyle = rgba(col, 0.9); c.lineWidth = 1.5;
      for (let i = 0; i < xs.length; i++) {                              // residual segments
        c.beginPath(); c.moveTo(m.X(xs[i]), m.Y(ys[i])); c.lineTo(m.X(xs[i]), m.Y(cur.w * xs[i] + cur.b)); c.stroke();
      }
      c.strokeStyle = col; c.lineWidth = 2.6;
      c.beginPath(); c.moveTo(m.X(BOX[0]), m.Y(cur.w * BOX[0] + cur.b)); c.lineTo(m.X(BOX[1]), m.Y(cur.w * BOX[1] + cur.b)); c.stroke();
      const r = Math.max(3, A.fs * 0.26);
      for (let i = 0; i < xs.length; i++) dot(c, m.X(xs[i]), m.Y(ys[i]), i === dragI ? r * 1.5 : r, t.ink, t.surface, 1.2);
      c.restore();
    }
    const hit = (px, py, tol) => {
      let best = -1, bd = tol * tol;
      if (!m) return -1;
      for (let i = 0; i < xs.length; i++) {
        const dx = m.X(xs[i]) - px, dy = m.Y(ys[i]) - py, d = dx * dx + dy * dy;
        if (d <= bd) { bd = d; best = i; }
      }
      return best;
    };
    cv.addEventListener('pointerdown', e => {
      if (e.button > 0 || inking()) return;
      const p = pos(cv, e);
      dragI = hit(p[0], p[1], e.pointerType === 'touch' ? 20 : 11);
      if (dragI < 0) return;
      try { cv.setPointerCapture(e.pointerId); } catch (_) { /* ignore */ }
      e.preventDefault(); draw();
    });
    cv.addEventListener('pointermove', e => {
      const p = pos(cv, e);
      if (dragI < 0) { cv.style.cursor = hit(p[0], p[1], 11) >= 0 ? 'grab' : 'default'; return; }
      cv.style.cursor = 'grabbing';
      xs[dragI] = clamp(m.ix(p[0]), BOX[0] + 0.05, BOX[1] - 0.05);
      ys[dragI] = clamp(m.iy(p[1]), BOX[2] + 0.1, BOX[3] - 0.1);
      draw();
    });
    const drop = () => { if (dragI >= 0) { dragI = -1; draw(); } };
    cv.addEventListener('pointerup', drop);
    cv.addEventListener('pointercancel', drop);
    const ro = watch(el, draw);
    draw();
    return { redraw: draw, onSlide: draw, destroy() { dead = true; ro.disconnect(); } };
  };

  /* ======================= 4.3 sigmoid on one feature ======================= */
  W.c4sigmoid = function (el) {
    const ui = shell(el, 'c4sig', 'The sigmoid on one feature');
    const pts = points1d(), best = logFit1d(pts), BOX = [-5, 5, -0.14, 1.14], W0 = { w: 0.5, b: 2 };
    const S = { w: W0.w, b: W0.b, timer: 0, ticks: 0 };
    let dead = false;
    const cv = h('<canvas aria-label="Labeled points on one feature axis with the sigmoid curve, the decision threshold and the miss of each point"></canvas>');
    ui.vis.appendChild(cv);
    const sw = slider(ui.panel, ui.id + 'w', 'Weight w', { min: -4, max: 8, step: 0.05, value: S.w, fmt: v => v.toFixed(2) }, v => { stop(); S.w = v; draw(); });
    const sb = slider(ui.panel, ui.id + 'b', 'Bias b', { min: -8, max: 8, step: 0.05, value: S.b, fmt: v => v.toFixed(2) }, v => { stop(); S.b = v; draw(); });
    const row = h(`<div class="btns"><button type="button" class="btn primary" id="${ui.id}p">Run gradient descent</button><button type="button" class="btn" id="${ui.id}r">Reset</button></div>`);
    ui.panel.appendChild(row);
    const bPlay = row.querySelector('.primary');
    const M = metrics(ui.panel, ['Log loss', 'Accuracy', 'Boundary x']);
    const eq = h('<div class="liveeq"></div>');
    ui.panel.appendChild(eq);
    ui.panel.appendChild(h('<div class="c4a-note notes-only">Class <b>1</b> points sit on the line p = 1, class <b>0</b> points on p = 0. The thin vertical bars show how far the predicted probability is from each label.</div>'));

    function draw() {
      if (dead) return;
      const L = logLoss1d(pts, S.w, S.b), xb = Math.abs(S.w) > 1e-6 ? -S.b / S.w : NaN;
      M[0].textContent = num(L, 3); M[1].textContent = Math.round(100 * logAcc1d(pts, S.w, S.b)) + '%';
      M[2].textContent = isFinite(xb) && Math.abs(xb) < 100 ? xb.toFixed(2) : '–';
      eq.innerHTML = `p = σ(<b>${S.w.toFixed(2)}</b>·x ${S.b < 0 ? '−' : '+'} <b>${Math.abs(S.b).toFixed(2)}</b>)`;
      ui.status.className = 'stable ' + (L - best.loss < 5e-4 ? 'ok' : 'bad');
      ui.status.textContent = L - best.loss < 5e-4 ? `Minimum log loss reached: ${best.loss.toFixed(3)}` : `Lowest possible log loss on these points: ${best.loss.toFixed(3)}`;
      const A = fit(cv, 1.5, 18, 15.5);
      if (!A) return;
      const t = theme(), c = A.ctx;
      const m = plot(A, BOX, { l: A.fs * 2.1, r: A.fs * 0.5, t: A.fs * 0.4, b: A.fs * 1.5 });
      const x0 = m.X(BOX[0]), x1 = m.X(BOX[1]), yT = m.Y(1), yB = m.Y(0);
      // shade the side where the model predicts class 1 (blue) and class 0 (maroon)
      if (isFinite(xb)) {
        const xc = clamp(m.X(xb), x0, x1), oneRight = S.w > 0;
        c.fillStyle = rgba(oneRight ? t.A : t.B, 0.07); c.fillRect(x0, yT, xc - x0, yB - yT);
        c.fillStyle = rgba(oneRight ? t.B : t.A, 0.07); c.fillRect(xc, yT, x1 - xc, yB - yT);
      } else {
        c.fillStyle = rgba(S.b >= 0 ? t.B : t.A, 0.07); c.fillRect(x0, yT, x1 - x0, yB - yT);
      }
      axes(A, m, t, { xt: [-4, -2, 0, 2, 4], yt: [0, 0.5, 1], xl: 'feature x', yl: 'P(y = 1 | x)' });
      c.save();
      c.setLineDash([5, 4]); c.strokeStyle = t.ink2; c.lineWidth = 1.2;
      c.beginPath(); c.moveTo(x0, m.Y(0.5)); c.lineTo(x1, m.Y(0.5)); c.stroke();
      if (isFinite(xb) && xb > BOX[0] && xb < BOX[1]) {
        c.strokeStyle = t.ink; c.lineWidth = 1.8;
        c.beginPath(); c.moveTo(m.X(xb), m.Y(BOX[2])); c.lineTo(m.X(xb), m.Y(BOX[3])); c.stroke();
      }
      c.restore();
      for (const p of pts) {                                    // miss of each point
        const q = sigmoid(S.w * p.x + S.b);
        c.strokeStyle = rgba(p.c ? t.B : t.A, 0.55); c.lineWidth = 1.5;
        c.beginPath(); c.moveTo(m.X(p.x), m.Y(p.c)); c.lineTo(m.X(p.x), m.Y(q)); c.stroke();
      }
      c.strokeStyle = t.ink; c.lineWidth = 2.6; c.lineJoin = 'round';
      c.beginPath();
      for (let i = 0; i <= 160; i++) {
        const x = BOX[0] + (BOX[1] - BOX[0]) * i / 160, y = m.Y(sigmoid(S.w * x + S.b));
        i ? c.lineTo(m.X(x), y) : c.moveTo(m.X(x), y);
      }
      c.stroke();
      const r = Math.max(3.5, A.fs * 0.3);
      for (const p of pts) {
        const wrong = (S.w * p.x + S.b >= 0) !== (p.c === 1);
        dot(c, m.X(p.x), m.Y(p.c), r, p.c ? t.b : t.a, wrong ? t.warn : t.surface, wrong ? 2.4 : 1.2);
      }
      if (isFinite(xb) && xb > BOX[0] && xb < BOX[1]) {
        const right = m.X(xb) < (x0 + x1) / 2;
        label(A, t, 'threshold p = 0.5', m.X(xb) + (right ? 6 : -6), m.Y(0.25), t.ink, right ? 'left' : 'right');
      }
    }
    function stop() { clearInterval(S.timer); S.timer = 0; bPlay.textContent = 'Run gradient descent'; }
    function sync() { sw.set(S.w); sb.set(S.b); }
    function step(n) {
      for (let k = 0; k < n; k++) { const g = logGrad1d(pts, S.w, S.b); S.w -= 0.6 * g[0]; S.b -= 0.6 * g[1]; }
    }
    function play() {
      if (S.timer) return stop();
      if (reduced()) { S.w = best.w; S.b = best.b; sync(); return draw(); }
      bPlay.textContent = 'Pause'; S.ticks = 0;
      S.timer = setInterval(() => {
        step(3); S.ticks++; sync(); draw();
        const g = logGrad1d(pts, S.w, S.b);
        if (Math.hypot(g[0], g[1]) < 2e-4 || S.ticks > 500 || !el.offsetParent) stop();
      }, 40);
    }
    bPlay.addEventListener('click', play);
    row.querySelector('.btn:not(.primary)').addEventListener('click', () => { stop(); S.w = W0.w; S.b = W0.b; sync(); draw(); });
    const ro = watch(el, draw);
    draw();
    return { redraw: draw, onSlide: draw, destroy() { dead = true; stop(); ro.disconnect(); } };
  };

  /* ======================= 4.3 softmax ======================= */
  W.c4softmax = function (el) {
    const ui = shell(el, 'c4sm', 'Softmax');
    const NAMES = ['A', 'B', 'C'], Z0 = [2, 1, 0], LIM = 6;
    const S = { z: Z0.slice(), T: 1, truth: 0 };
    let dead = false;
    const cv = h('<canvas aria-label="Bar chart of three logits on the left and the softmax probabilities on the right"></canvas>');
    ui.vis.appendChild(cv);
    const grid = h('<div class="c4a-grid2"></div>');
    ui.panel.appendChild(grid);
    const sl = NAMES.map((nm, k) => slider(grid, ui.id + 'z' + k, `Logit z<sub>${nm}</sub>`, { min: -LIM, max: LIM, step: 0.1, value: S.z[k], fmt: v => v.toFixed(1) }, v => { S.z[k] = v; draw(); }));
    const sT = slider(grid, ui.id + 't', 'Temperature T', { min: 0.2, max: 5, step: 0.1, value: 1, fmt: v => v.toFixed(1) }, v => { S.T = v; draw(); });
    const row = h(`<div class="btns"><button type="button" class="btn" id="${ui.id}u">All logits +1</button><button type="button" class="btn" id="${ui.id}d">All logits −1</button><button type="button" class="btn" id="${ui.id}r">Reset</button></div>`);
    ui.panel.appendChild(row);
    const [bUp, bDown, bReset] = row.querySelectorAll('button');
    const tr = h('<div><div class="mini">True class (for the loss)</div></div>');
    ui.panel.appendChild(tr);
    const trSeg = seg(tr, ui.id + 'c', 'True class', NAMES.map((nm, k) => [String(k), nm]), '0', k => { S.truth = +k; draw(); });
    const M = metrics(ui.panel, ['p<sub>A</sub> / p<sub>B</sub>', 'Sum of p', 'Loss −ln p']);
    const eq = h('<div class="liveeq"></div>');
    ui.panel.appendChild(eq);

    function draw() {
      if (dead) return;
      const p = softmax(S.z, S.T), dz = S.z[0] - S.z[1];
      M[0].textContent = num(p[0] / p[1], p[0] / p[1] >= 100 ? 0 : 2); M[1].textContent = num(p[0] + p[1] + p[2], 3); M[2].textContent = num(-Math.log(p[S.truth]), 3);
      eq.innerHTML = `p<sub>A</sub>/p<sub>B</sub> = e<sup>(z<sub>A</sub> − z<sub>B</sub>)/T</sup> = e<sup><b>${(dz / S.T).toFixed(2)}</b></sup>`;
      bUp.disabled = Math.max.apply(null, S.z) > LIM - 1 + 1e-9; bDown.disabled = Math.min.apply(null, S.z) < -LIM + 1 - 1e-9;
      const top = p.indexOf(Math.max.apply(null, p));
      ui.status.textContent = `Predicted class: ${NAMES[top]} (p = ${p[top].toFixed(3)})`;
      const A = fit(cv, 1.5, 17, 15);
      if (!A) return;
      const t = theme(), c = A.ctx, cols = [t.a, t.b, t.good];
      const f = Math.round(A.fs * 0.72), padT = A.fs * 1.7, padB = A.fs * 0.6, rowH = (A.h - padT - padB) / 3, bar = rowH * 0.5;
      const lx0 = A.fs * 1.6, lx1 = A.w * 0.47, rx0 = A.w * 0.56, rx1 = A.w - A.fs * 3.4, mid = (lx0 + lx1) / 2, half = (lx1 - lx0) / 2;
      c.font = `600 ${f}px ${t.font}`; c.textBaseline = 'middle';
      c.fillStyle = t.ink2; c.textAlign = 'center';
      c.fillText('logits z', mid, A.fs * 0.8); c.fillText('probabilities p = softmax(z / T)', (rx0 + rx1) / 2, A.fs * 0.8);
      c.strokeStyle = t.line; c.lineWidth = 1;
      [-LIM, -LIM / 2, 0, LIM / 2, LIM].forEach(v => { const x = Math.round(mid + v / LIM * half) + 0.5; c.beginPath(); c.moveTo(x, padT - 4); c.lineTo(x, A.h - padB); c.stroke(); });
      [0, 0.5, 1].forEach(v => { const x = Math.round(rx0 + v * (rx1 - rx0)) + 0.5; c.beginPath(); c.moveTo(x, padT - 4); c.lineTo(x, A.h - padB); c.stroke(); });
      c.strokeStyle = t.ink2; c.beginPath(); c.moveTo(Math.round(mid) + 0.5, padT - 4); c.lineTo(Math.round(mid) + 0.5, A.h - padB); c.stroke();
      for (let k = 0; k < 3; k++) {
        const y = padT + rowH * (k + 0.5), zw = clamp(S.z[k] / LIM, -1, 1) * half;
        c.fillStyle = rgba(cols[k], 0.75);
        c.fillRect(Math.min(mid, mid + zw), y - bar / 2, Math.abs(zw), bar);
        c.fillRect(rx0, y - bar / 2, p[k] * (rx1 - rx0), bar);
        if (k === S.truth) { c.strokeStyle = t.ink; c.lineWidth = 2; c.strokeRect(rx0 - 3, y - bar / 2 - 3, (rx1 - rx0) + 6, bar + 6); }
        c.fillStyle = t.ink; c.textAlign = 'left'; c.font = `700 ${Math.round(f * 1.15)}px ${t.font}`;
        c.fillText(NAMES[k], A.fs * 0.4, y);
        c.font = `600 ${f}px ${t.font}`;
        label(A, t, S.z[k].toFixed(1), zw >= 0 ? mid + zw + 5 : mid + zw - 5, y, t.ink, zw >= 0 ? 'left' : 'right');
        label(A, t, p[k].toFixed(3), rx0 + p[k] * (rx1 - rx0) + 6, y, t.ink, 'left');
      }
    }
    const shift = d => { S.z = S.z.map(v => +(v + d).toFixed(1)); sl.forEach((s, k) => s.set(S.z[k])); draw(); };
    bUp.addEventListener('click', () => shift(1));
    bDown.addEventListener('click', () => shift(-1));
    bReset.addEventListener('click', () => { S.z = Z0.slice(); S.T = 1; S.truth = 0; sl.forEach((s, k) => s.set(S.z[k])); sT.set(1); trSeg.set('0'); draw(); });
    const ro = watch(el, draw);
    draw();
    return { redraw: draw, onSlide: draw, destroy() { dead = true; ro.disconnect(); } };
  };

  /* ======================= 4.4 threshold, confusion matrix, ROC / PR ======================= */
  W.c4metrics = function (el) {
    const ui = shell(el, 'c4met', 'Threshold and metrics');
    const N = 1000, BOX = [-3.5, 6.5];
    const S = { t: 1, d: 2, prev: 0.5, curve: 'roc' };
    let dead = false, m = null, dragging = false;
    const cv = h('<canvas class="c4a-drag" aria-label="Score distributions of the negative and positive class with a draggable decision threshold" style="cursor:ew-resize"></canvas>');
    ui.vis.appendChild(cv);
    const two = h('<div class="c4a-two"><div><canvas aria-label="ROC or precision-recall curve with the current operating point"></canvas></div><div class="panel"></div></div>');
    ui.vis.appendChild(two);
    const cv2 = two.querySelector('canvas'), ctl = two.querySelector('.panel');
    const sT = slider(ctl, ui.id + 't', 'Threshold t', { min: -3, max: 6, step: 0.05, value: S.t, fmt: v => v.toFixed(2) }, v => { S.t = v; draw(); });
    slider(ctl, ui.id + 'd', 'Class separation', { min: 0, max: 4, step: 0.1, value: S.d, fmt: v => v.toFixed(1) }, v => { S.d = v; draw(); });
    slider(ctl, ui.id + 'p', 'Positives in the data', { min: 1, max: 50, step: 1, value: 50, fmt: v => v + '%' }, v => { S.prev = v / 100; draw(); });
    const cm = h(`<div class="c4a-cm" role="group" aria-label="Confusion matrix"><span></span><span>Predicted +</span><span>Predicted −</span>
      <span>Actual +</span><div class="c4a-ok"><i>TP</i><b></b></div><div class="c4a-err"><i>FN</i><b></b></div>
      <span>Actual −</span><div class="c4a-err"><i>FP</i><b></b></div><div class="c4a-ok"><i>TN</i><b></b></div></div>`);
    ui.panel.appendChild(cm);
    const CB = cm.querySelectorAll('b');
    const M = metrics(ui.panel, ['Accuracy', 'Precision', 'Recall', 'F1', 'FPR', 'AUC']);
    seg(ui.panel, ui.id + 'c', 'Curve to show', [['roc', 'ROC curve'], ['pr', 'Precision-recall']], S.curve, k => { S.curve = k; draw(); });
    const note = h('<div class="c4a-note" aria-live="polite"></div>');
    ui.panel.appendChild(note);

    function draw() {
      if (dead) return;
      const c0 = confusion({ n: N, prev: S.prev, d: S.d, t: S.t });
      CB[0].textContent = c0.tp; CB[1].textContent = c0.fn; CB[2].textContent = c0.fp; CB[3].textContent = c0.tn;
      M[0].textContent = pct(c0.acc); M[1].textContent = pct(c0.prec); M[2].textContent = pct(c0.rec);
      M[3].textContent = num(c0.f1, 3); M[4].textContent = pct(c0.fpr); M[5].textContent = num(aucOf(S.d), 3);
      const base = 1 - (c0.tp + c0.fn) / N;
      ui.status.className = 'stable ' + (c0.acc > base + 1e-9 ? 'ok' : 'bad');
      ui.status.textContent = `Always answering "negative" scores ${pct(base)} accuracy`;
      note.innerHTML = `<b>${N}</b> examples: ${c0.tp + c0.fn} positive, ${c0.fp + c0.tn} negative. Drag the threshold on the plot. Scores at or above it are called positive.`;
      const t = theme();
      const A = fit(cv, 2.5, 10.5);
      if (A) {
        const c = A.ctx, ymax = 0.44 * Math.max(S.prev, 1 - S.prev);
        m = plot(A, [BOX[0], BOX[1], 0, ymax], { l: A.fs * 0.5, r: A.fs * 0.5, t: A.fs * 1.5, b: A.fs * 1.4 });
        const dens = (k, s) => (k ? S.prev * pdf(s - S.d) : (1 - S.prev) * pdf(s));
        const area = (k, a, b, alpha) => {
          a = clamp(a, BOX[0], BOX[1]); b = clamp(b, BOX[0], BOX[1]);
          if (b <= a) return;
          c.beginPath(); c.moveTo(m.X(a), m.Y(0));
          for (let i = 0; i <= 80; i++) { const s = a + (b - a) * i / 80; c.lineTo(m.X(s), m.Y(dens(k, s))); }
          c.lineTo(m.X(b), m.Y(0)); c.closePath();
          c.fillStyle = rgba(k ? t.B : t.A, alpha); c.fill();
        };
        area(0, BOX[0], S.t, 0.1); area(0, S.t, BOX[1], 0.5);        // TN light, FP strong
        area(1, S.t, BOX[1], 0.1); area(1, BOX[0], S.t, 0.5);        // TP light, FN strong
        [0, 1].forEach(k => {
          c.strokeStyle = k ? t.b : t.a; c.lineWidth = 2; c.beginPath();
          for (let i = 0; i <= 200; i++) { const s = BOX[0] + (BOX[1] - BOX[0]) * i / 200; i ? c.lineTo(m.X(s), m.Y(dens(k, s))) : c.moveTo(m.X(s), m.Y(dens(k, s))); }
          c.stroke();
        });
        axes(A, m, t, { xt: [-2, 0, 2, 4, 6], xl: 'model score' });
        const xt = m.X(S.t);
        c.strokeStyle = t.ink; c.lineWidth = 2.4; c.beginPath(); c.moveTo(xt, A.fs * 1.1); c.lineTo(xt, m.Y(0)); c.stroke();
        dot(c, xt, A.fs * 1.1, Math.max(5, A.fs * 0.38), t.ink, t.surface, 2);
        label(A, t, '← predict negative', xt - A.fs * 0.8, A.fs * 0.6, t.ink2, 'right');
        label(A, t, 'predict positive →', xt + A.fs * 0.8, A.fs * 0.6, t.ink2, 'left');
        label(A, t, 'negatives', m.X(-1.1), m.Y(dens(0, 0) * 0.55), t.a, 'right');
        label(A, t, 'positives', m.X(S.d + 1.1), Math.min(m.Y(dens(1, S.d) * 0.55), m.Y(0) - A.fs * 0.5), t.b, 'left');
        if (S.t < BOX[1] - 0.6) label(A, t, 'FP', m.X(Math.max(S.t, 0) + 0.25), m.Y(0) - A.fs * 0.55, t.a, 'left');
        if (S.t > BOX[0] + 0.6) label(A, t, 'FN', m.X(Math.min(S.t, S.d) - 0.25), m.Y(0) - A.fs * 0.55, t.b, 'right');
      }
      const B = fit(cv2, 1.25, 8.6);
      if (B) {
        const c = B.ctx, roc = S.curve === 'roc';
        const q = plot(B, [0, 1, 0, 1.02], { l: B.fs * 1.9, r: B.fs * 0.6, t: B.fs * 0.4, b: B.fs * 1.5 });
        axes(B, q, t, { xt: [0, 0.5, 1], yt: [0, 0.5, 1], xl: roc ? 'FPR' : 'recall', yl: roc ? 'TPR' : 'precision' });
        c.save(); c.setLineDash([4, 4]); c.strokeStyle = t.ink2; c.lineWidth = 1.2; c.beginPath();
        if (roc) { c.moveTo(q.X(0), q.Y(0)); c.lineTo(q.X(1), q.Y(1)); } else { c.moveTo(q.X(0), q.Y(S.prev)); c.lineTo(q.X(1), q.Y(S.prev)); }
        c.stroke(); c.restore();
        c.strokeStyle = t.ink; c.lineWidth = 2.2; c.lineJoin = 'round'; c.beginPath();
        for (let i = 0; i <= 240; i++) {
          const s = 9 - 15 * i / 240, p = roc ? rocPoint(S.d, s) : prPoint(S.d, s, S.prev);
          i ? c.lineTo(q.X(p[0]), q.Y(p[1])) : c.moveTo(q.X(p[0]), q.Y(p[1]));
        }
        c.stroke();
        const p = roc ? rocPoint(S.d, S.t) : prPoint(S.d, S.t, S.prev);
        dot(c, q.X(p[0]), q.Y(p[1]), Math.max(4.5, B.fs * 0.36), t.a, t.surface, 2);
      }
    }
    const setT = e => { if (!m) return; S.t = clamp(Math.round(m.ix(pos(cv, e)[0]) * 20) / 20, -3, 6); sT.set(S.t); draw(); };
    cv.addEventListener('pointerdown', e => {
      if (e.button > 0 || inking()) return;
      dragging = true;
      try { cv.setPointerCapture(e.pointerId); } catch (_) { /* ignore */ }
      e.preventDefault(); setT(e);
    });
    cv.addEventListener('pointermove', e => { if (dragging) setT(e); });
    cv.addEventListener('pointerup', () => { dragging = false; });
    cv.addEventListener('pointercancel', () => { dragging = false; });
    const ro = watch(el, draw);
    draw();
    return { redraw: draw, onSlide: draw, destroy() { dead = true; ro.disconnect(); } };
  };

  /* ======================= 4.7 k-nearest neighbors ======================= */
  W.c4knn = function (el) {
    const ui = shell(el, 'c4knn', 'k-nearest neighbors');
    const BOX = [-1.75, 2.75, -1.3, 1.8], NAMES = ['A', 'B'], NX = 66, MAXPTS = 240;
    let pts = moons(80, 0.3, 5), m = null, grid = null, dead = false, down = false;
    const S = { k: 5, metric: 'euclid', weighted: false, mode: 'query', q: [0.5, 0.25], dirty: true };
    const cv = h('<canvas class="c4a-drag" style="cursor:crosshair" aria-label="Two classes of points with the k-nearest-neighbor decision regions; move over the plot to see the neighbors of a query point, or click to add a point"></canvas>');
    ui.vis.appendChild(cv);
    const off = document.createElement('canvas');
    const change = () => { S.dirty = true; draw(); };
    slider(ui.panel, ui.id + 'k', 'Neighbors k', { min: 1, max: 25, step: 2, value: S.k, fmt: v => String(v) }, v => { S.k = v; change(); });
    seg(ui.panel, ui.id + 'd', 'Distance metric', [['euclid', 'Euclidean'], ['manhattan', 'Manhattan']], S.metric, k => { S.metric = k; change(); });
    const md = h('<div><div class="mini">A click on the plot…</div></div>');
    ui.panel.appendChild(md);
    seg(md, ui.id + 'm', 'What a click on the plot does', [['query', 'moves the query'], ['add0', 'adds an A'], ['add1', 'adds a B']], S.mode, k => { S.mode = k; draw(); });
    checkbox(ui.panel, ui.id + 'w', 'Weight votes by 1 / distance', false, v => { S.weighted = v; change(); });
    const M = metrics(ui.panel, ['Vote A : B', 'Train acc.', 'Leave-one-out']);
    const row = h(`<div class="btns"><button type="button" class="btn" id="${ui.id}r">Reset points</button></div>`);
    ui.panel.appendChild(row);
    const note = h('<div class="c4a-note notes-only" aria-live="polite"></div>');
    ui.panel.appendChild(note);
    row.querySelector('button').addEventListener('click', () => { pts = moons(80, 0.3, 5); change(); });

    function regions(A) {
      const ny = Math.max(2, Math.round(NX * A.h / A.w)), key = NX + 'x' + ny + '|' + m.box.map(v => v.toFixed(4)).join(',');
      if (!S.dirty && grid && grid.key === key) return;
      const f = new Float32Array(NX * ny), k = Math.min(S.k, pts.length);
      for (let j = 0; j < ny; j++) for (let i = 0; i < NX; i++) {
        const p = m.inv((i + 0.5) * A.w / NX, (j + 0.5) * A.h / ny), r = knn(pts, p[0], p[1], k, S.metric, S.weighted, -1);
        const tot = r.votes[0] + r.votes[1];
        f[j * NX + i] = tot > 0 ? (r.label ? Math.max(r.votes[1] / tot, 0.5001) : Math.min(r.votes[1] / tot, 0.4999)) : 0.5;
      }
      grid = { key, ny, f, acc: knnAccuracy(pts, k, S.metric, S.weighted, false), loo: knnAccuracy(pts, Math.min(k, pts.length - 1), S.metric, S.weighted, true) };
      S.dirty = false;
    }
    function draw() {
      if (dead) return;
      const A = fit(cv, 1.45, 19, 16);
      if (!A) return;
      const t = theme(), c = A.ctx, k = Math.min(S.k, pts.length);
      t.a = css('--p-rose'); t.b = css('--p-blue'); t.A = rgb(t.a); t.B = rgb(t.b);   // class colors of Sections 4.3-4.7
      m = iso(A.w, A.h, BOX);
      regions(A);
      if (off.width !== NX || off.height !== grid.ny) { off.width = NX; off.height = grid.ny; }
      const o = off.getContext('2d'), img = o.createImageData(NX, grid.ny), d = img.data;
      for (let i = 0; i < grid.f.length; i++) {
        const fB = grid.f[i], col = mix(t.S, fB > 0.5 ? t.B : t.A, 0.1 + 0.26 * Math.abs(2 * fB - 1));
        d[4 * i] = col[0]; d[4 * i + 1] = col[1]; d[4 * i + 2] = col[2]; d[4 * i + 3] = 255;
      }
      o.putImageData(img, 0, 0);
      c.save(); c.imageSmoothingEnabled = false; c.drawImage(off, 0, 0, A.w, A.h); c.restore();
      const r = knn(pts, S.q[0], S.q[1], k, S.metric, S.weighted, -1), qx = m.X(S.q[0]), qy = m.Y(S.q[1]), R = r.radius * m.s;
      // the neighborhood: a circle for Euclidean distance, a diamond for Manhattan distance
      c.strokeStyle = t.ink; c.lineWidth = 1.4; c.setLineDash([5, 4]); c.beginPath();
      if (S.metric === 'manhattan') { c.moveTo(qx, qy - R); c.lineTo(qx + R, qy); c.lineTo(qx, qy + R); c.lineTo(qx - R, qy); c.closePath(); } else c.arc(qx, qy, R, 0, 2 * Math.PI);
      c.stroke(); c.setLineDash([]);
      c.lineWidth = 1.6;
      for (const nb of r.nb) { c.strokeStyle = rgba(pts[nb.i].c ? t.B : t.A, 0.9); c.beginPath(); c.moveTo(qx, qy); c.lineTo(m.X(pts[nb.i].x), m.Y(pts[nb.i].y)); c.stroke(); }
      const rad = Math.max(3.5, A.fs * 0.3), near = new Set(r.nb.map(nb => nb.i));
      pts.forEach((p, i) => dot(c, m.X(p.x), m.Y(p.y), near.has(i) ? rad * 1.25 : rad, p.c ? t.b : t.a, near.has(i) ? t.ink : t.surface, near.has(i) ? 2.2 : 1.2));
      const s = Math.max(6, A.fs * 0.5);
      c.strokeStyle = t.surface; c.lineWidth = 5; c.lineCap = 'round';
      for (let pass = 0; pass < 2; pass++) {
        c.beginPath(); c.moveTo(qx - s, qy - s); c.lineTo(qx + s, qy + s); c.moveTo(qx + s, qy - s); c.lineTo(qx - s, qy + s); c.stroke();
        c.strokeStyle = r.label ? t.b : t.a; c.lineWidth = 3;
      }
      c.lineCap = 'butt';
      const v = r.votes, fmtV = x => (S.weighted ? x.toFixed(1) : String(x));
      M[0].textContent = fmtV(v[0]) + ' : ' + fmtV(v[1]); M[1].textContent = pct(grid.acc); M[2].textContent = pct(grid.loo);
      ui.status.textContent = `${pts.length} points · query is classified ${NAMES[r.label]}`;
      note.innerHTML = `Class <b>A</b> = rose, <b>B</b> = blue. The dashed ${S.metric === 'manhattan' ? 'diamond' : 'circle'} reaches the ${k === 1 ? 'nearest' : k + 'th nearest'} point. Paler shading means a closer vote.`;
    }
    const act = e => {
      if (!m) return;
      const p = pos(cv, e), q = m.inv(p[0], p[1]);
      if (S.mode === 'query') { S.q = [clamp(q[0], m.box[0], m.box[1]), clamp(q[1], m.box[2], m.box[3])]; draw(); }
      else if (e.type === 'pointerdown' && pts.length < MAXPTS) { pts.push({ x: q[0], y: q[1], c: S.mode === 'add1' ? 1 : 0 }); change(); }
    };
    cv.addEventListener('pointerdown', e => {
      if (e.button > 0 || inking()) return;
      down = true;
      try { cv.setPointerCapture(e.pointerId); } catch (_) { /* ignore */ }
      e.preventDefault(); act(e);
    });
    cv.addEventListener('pointermove', e => { if (S.mode === 'query' && (down || e.pointerType === 'mouse') && !inking()) act(e); });
    cv.addEventListener('pointerup', () => { down = false; });
    cv.addEventListener('pointercancel', () => { down = false; });
    const ro = watch(el, draw);
    draw();
    return { redraw: draw, onSlide: draw, destroy() { dead = true; ro.disconnect(); } };
  };
})();
