/* Chapter 5 (Unsupervised machine learning), sections 5.1 to 5.4.
   Widgets:  c5wcss    k-means step by step next to its objective: WCSS after every assign and every update step
             c5elbow   choose k: clusters for k = 1..8, the elbow curve and the mean silhouette
             c5quant   k-means on the colors of a picture (color quantization)
   The algorithms at the top touch no DOM, so they can be tested in node:
       const L = require('./site/js/widgets-ch05a.js');
   Contract: Widgets.NAME(el, ctx) -> { redraw(), onSlide?(), play?(), destroy?() } */
(function () {
  'use strict';

  /* =====================================================================
     Part 1. Pure algorithms (no window, no document)
     ===================================================================== */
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
  // points are arrays of numbers (any dimension)
  function d2(p, q) { let s = 0; for (let i = 0; i < p.length; i++) { const t = p[i] - q[i]; s += t * t; } return s; }
  function assign(X, C) {
    const lab = new Int32Array(X.length);
    for (let i = 0; i < X.length; i++) {
      let b = 0, bd = Infinity;
      for (let j = 0; j < C.length; j++) { const d = d2(X[i], C[j]); if (d < bd) { bd = d; b = j; } }
      lab[i] = b;
    }
    return lab;
  }
  // centroid of every cluster; an empty cluster keeps its old centroid
  function update(X, lab, C) {
    const k = C.length, dim = X[0].length, S = [], n = new Array(k).fill(0);
    for (let j = 0; j < k; j++) S.push(new Array(dim).fill(0));
    for (let i = 0; i < X.length; i++) { n[lab[i]]++; for (let t = 0; t < dim; t++) S[lab[i]][t] += X[i][t]; }
    return S.map((s, j) => n[j] ? s.map(v => v / n[j]) : C[j].slice());
  }
  function wcss(X, lab, C) { let s = 0; for (let i = 0; i < X.length; i++) s += d2(X[i], C[lab[i]]); return s; }
  function randomInit(X, k, r) {
    const used = new Set(), C = [];
    while (C.length < k) { const i = Math.floor(r() * X.length); if (!used.has(i)) { used.add(i); C.push(X[i].slice()); } }
    return C;
  }
  // k-means++: the first centroid uniformly, every next one with probability proportional to D(x)^2
  function kppInit(X, k, r) {
    const C = [X[Math.floor(r() * X.length)].slice()], D = X.map(p => d2(p, C[0]));
    while (C.length < k) {
      let tot = 0; for (const v of D) tot += v;
      let u = r() * tot, i = 0;
      while (i < X.length - 1 && (u -= D[i]) > 0) i++;
      C.push(X[i].slice());
      for (let t = 0; t < X.length; t++) D[t] = Math.min(D[t], d2(X[t], X[i]));
    }
    return C;
  }
  // Lloyd's algorithm with a record of every half step: trace[s] = { C, lab, J, kind: 'init' | 'assign' | 'update', changed }
  function lloydTrace(X, C0, maxIter) {
    let C = C0.map(c => c.slice()), lab = null;
    const trace = [{ kind: 'init', C: C.map(c => c.slice()), lab: null, J: null, changed: X.length }];
    for (let it = 0; it < (maxIter || 100); it++) {
      const nl = assign(X, C);
      let changed = 0;
      for (let i = 0; i < X.length; i++) if (!lab || nl[i] !== lab[i]) changed++;
      lab = nl;
      trace.push({ kind: 'assign', C: C.map(c => c.slice()), lab, J: wcss(X, lab, C), changed });
      if (changed === 0) break;
      C = update(X, lab, C);
      trace.push({ kind: 'update', C: C.map(c => c.slice()), lab, J: wcss(X, lab, C), changed: 0 });
    }
    return trace;
  }
  function kmeans(X, k, r, nInit, maxIter) {
    let best = null;
    for (let s = 0; s < (nInit || 1); s++) {
      let C = kppInit(X, k, r), lab = null;
      for (let it = 0; it < (maxIter || 100); it++) {
        const nl = assign(X, C);
        let same = !!lab;
        if (lab) for (let i = 0; i < X.length && same; i++) same = nl[i] === lab[i];
        lab = nl;
        if (same) break;
        C = update(X, lab, C);
      }
      const J = wcss(X, lab, C);
      if (!best || J < best.J) best = { C, lab, J };
    }
    return best;
  }
  // mean silhouette (Euclidean); undefined for k = 1. A point alone in its cluster gets s = 0.
  function silhouette(X, lab, k) {
    if (k < 2) return null;
    const n = X.length, size = new Array(k).fill(0);
    for (let i = 0; i < n; i++) size[lab[i]]++;
    let tot = 0;
    const sum = new Float64Array(k);
    for (let i = 0; i < n; i++) {
      sum.fill(0);
      for (let t = 0; t < n; t++) if (t !== i) sum[lab[t]] += Math.sqrt(d2(X[i], X[t]));
      const own = lab[i];
      if (size[own] < 2) continue;
      const a = sum[own] / (size[own] - 1);
      let b = Infinity;
      for (let j = 0; j < k; j++) if (j !== own && size[j]) b = Math.min(b, sum[j] / size[j]);
      tot += (b - a) / Math.max(a, b);
    }
    return tot / n;
  }
  // data sets
  function blobData(seed, specs) {
    const r = mulberry32(seed), g = gaussFrom(r), X = [];
    for (const [cx, cy, s, n] of specs) for (let i = 0; i < n; i++) X.push([cx + s * g(), cy + s * g()]);
    return X;
  }
  const WCSS_SPECS = [[-2.6, 1.7, 0.42, 70], [1.4, 1.5, 1.05, 110], [-1.7, -1.6, 0.85, 100], [2.4, -2.0, 0.4, 70]];
  function elbowData(kind) {
    if (kind === 'uniform') {
      const r = mulberry32(77), X = [];
      for (let i = 0; i < 200; i++) X.push([-3 + 6 * r(), -3 + 6 * r()]);
      return X;
    }
    return blobData(31, [[-2, 1.6, 0.5, 50], [1.9, 1.9, 0.5, 50], [-1.5, -1.8, 0.5, 50], [2.1, -1.4, 0.5, 50]]);
  }
  // every k from 1 to kMax: the best of nInit k-means++ runs, its WCSS and mean silhouette
  function elbowTable(X, kMax, seed, nInit) {
    const r = mulberry32(seed), rows = [];
    for (let k = 1; k <= kMax; k++) {
      const b = kmeans(X, k, r, nInit || 5);
      rows.push({ k, C: b.C, lab: b.lab, J: b.J, s: silhouette(X, b.lab, k) });
    }
    return rows;
  }
  // a small procedurally drawn landscape (RGB 0..255), width x height
  function picture(w, h) {
    const px = [], rn = mulberry32(42), sm = (a, b, x) => { const t = Math.max(0, Math.min(1, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
    const lerp = (p, q, t) => [p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t, p[2] + (q[2] - p[2]) * t];
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const u = x / w, v = y / h;
      let c = lerp([38, 70, 160], [250, 160, 90], sm(0.05, 0.62, v));                       // sky: deep blue to orange
      const ds = Math.hypot(u - 0.7, (v - 0.42) * h / w);
      if (ds < 0.085) c = lerp([255, 236, 140], [255, 200, 80], ds / 0.085);                // sun
      else if (ds < 0.16) c = lerp(c, [255, 214, 120], 0.55 * (1 - (ds - 0.085) / 0.075));  // glow
      const hill1 = 0.6 + 0.07 * Math.sin(u * 7.0 + 0.6) + 0.03 * Math.sin(u * 17.0);
      const hill2 = 0.74 + 0.05 * Math.sin(u * 5.2 + 2.2) + 0.02 * Math.sin(u * 23.0 + 1);
      if (v > hill1) c = lerp([96, 80, 150], [60, 52, 110], sm(hill1, 1, v));                  // far hills, purple
      if (v > hill2) c = lerp([70, 150, 80], [28, 90, 50], sm(hill2, 1, v));                    // near hills, green
      const hx = (u - 0.22) / 0.09, hy = v - (hill2 - 0.02);                                   // a small red house
      if (Math.abs(hx) < 1 && hy > -0.1 && hy < 0.03) c = Math.abs(hx) < 0.35 && hy > -0.04 ? [250, 220, 120] : [190, 50, 45];
      if (Math.abs(hx) < 1.25 - (hy + 0.1) * -12 && hy > -0.17 && hy <= -0.1) c = [90, 40, 40];
      px.push(c.map(v => Math.max(0, Math.min(255, Math.round(v + 10 * (rn() - 0.5))))));   // a little grain
    }
    return px;
  }
  function quantize(px, k, seed) {
    const r = mulberry32(seed || 1);
    // fit on a fixed subsample for speed, then assign every pixel
    const sample = [];
    for (let i = 0; i < px.length; i += 3) sample.push(px[i]);
    let C = kppInit(sample, Math.min(k, sample.length), r), lab = null;
    for (let it = 0; it < 30; it++) {
      const nl = assign(sample, C);
      let same = !!lab;
      if (lab) for (let i = 0; i < nl.length && same; i++) same = nl[i] === lab[i];
      lab = nl;
      if (same) break;
      C = update(sample, lab, C);
    }
    const all = assign(px, C);
    let err = 0;
    for (let i = 0; i < px.length; i++) err += d2(px[i], C[all[i]]);
    return { C, lab: all, rmse: Math.sqrt(err / (3 * px.length)) };
  }

  const LIB = { mulberry32, gaussFrom, d2, assign, update, wcss, randomInit, kppInit, lloydTrace, kmeans, silhouette, blobData, WCSS_SPECS, elbowData, elbowTable, picture, quantize };
  if (typeof window === 'undefined') { if (typeof module !== 'undefined') module.exports = LIB; return; }

  /* =====================================================================
     Part 2. Shared DOM and canvas helpers
     ===================================================================== */
  const W = (window.Widgets = window.Widgets || {});
  const G = window.GD;
  let uid = 0;
  const CSS = `
.c5a-hint { flex: 1 1 18em; font: 400 .78em/1.4 var(--ui); color: var(--ink-2); }
.c5a canvas { width: 100%; display: block; background: var(--surface); outline: 1px solid var(--line); outline-offset: -1px; }
.c5a-stack { display: grid; gap: .5em; align-content: start; }
.c5a-note { font: 400 .8em/1.45 var(--ui); color: var(--ink-2); min-height: 4.4em; }
.c5a-note b { color: var(--ink); }
.c5a-seg { display: flex; gap: .4em; }
.c5a-seg .btn { flex: 1; }
.c5a-seg .btn[aria-pressed="true"] { background: var(--p-blue); border-color: var(--p-blue); color: var(--surface); }
.c5a-key { display: flex; flex-wrap: wrap; gap: .2em 1em; font: 600 .72em var(--ui); color: var(--ink-2); }
.c5a-key i { display: inline-block; width: .8em; height: .8em; border-radius: 50%; margin-right: .3em; vertical-align: -.05em; }
.c5a-pics { display: grid; grid-template-columns: 1fr 1fr; gap: .5em; }
.c5a-pics figure { margin: 0; display: grid; gap: .25em; }
.c5a-pics figcaption { font: 700 .72em var(--ui); color: var(--ink-2); text-align: center; }
.c5a-pics canvas { image-rendering: pixelated; }
.c5a-pal { display: flex; flex-wrap: wrap; gap: 2px; height: 2.6em; overflow: hidden; align-content: flex-start; }
.c5a-pal span { width: 1.15em; height: 1.15em; border-radius: 3px; outline: 1px solid var(--line); }
.c5a-pal.dense span { width: 0.6em; height: 0.6em; border-radius: 2px; }
`;
  if (!document.getElementById('c5a-css')) {
    const st = document.createElement('style');
    st.id = 'c5a-css'; st.textContent = CSS;
    document.head.appendChild(st);
  }
  const reduced = () => !!(G.reducedMotion && G.reducedMotion());
  function theme() {
    const t = {
      ink: G.css('--ink'), ink2: G.css('--ink-2'), line: G.css('--line'), sunk: G.css('--sunk'), surface: G.css('--surface'),
      blue: G.css('--p-blue'), orange: G.css('--p-orange'), font: G.css('--ui') || 'sans-serif'
    };
    t.pal = ['--p-blue', '--p-orange', '--p-teal', '--p-purple', '--p-gold', '--p-green', '--p-rose', '--p-slate'].map(v => G.css(v));
    return t;
  }
  function fit(cv, ratio, capEm) {
    if (!cv.offsetParent) return null;
    const w = cv.clientWidth;
    if (!w) return null;
    const fs = parseFloat(getComputedStyle(cv).fontSize) || 16;
    const h = Math.max(40, Math.round(Math.min(w / ratio, fs * (capEm || 19))));
    cv.style.height = h + 'px';
    const A = G.fit(cv);
    A.ctx.clearRect(0, 0, A.w, A.h);
    A.fs = fs;
    return A;
  }
  function isoMap(w, h, b, pad) {
    pad = pad || 0;
    const s = Math.min((w - 2 * pad) / (b[1] - b[0]), (h - 2 * pad) / (b[3] - b[2]));
    const cx = (b[0] + b[1]) / 2, cy = (b[2] + b[3]) / 2;
    return { s, X: x => w / 2 + (x - cx) * s, Y: y => h / 2 - (y - cy) * s };
  }
  function boundsOf(X, m) {
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (const p of X) { x0 = Math.min(x0, p[0]); x1 = Math.max(x1, p[0]); y0 = Math.min(y0, p[1]); y1 = Math.max(y1, p[1]); }
    const dx = (x1 - x0) * (m || 0.05), dy = (y1 - y0) * (m || 0.05);
    return [x0 - dx, x1 + dx, y0 - dy, y1 + dy];
  }
  function dot(c, x, y, r, fill, stroke, lw) {
    c.beginPath(); c.arc(x, y, r, 0, 2 * Math.PI);
    if (fill) { c.fillStyle = fill; c.fill(); }
    if (stroke) { c.lineWidth = lw || 1.5; c.strokeStyle = stroke; c.stroke(); }
  }
  function cross(c, x, y, s, color, bg) {
    c.lineCap = 'round';
    [[s * 0.9, bg], [s * 0.45, color]].forEach(([lw, sc]) => {
      c.lineWidth = lw; c.strokeStyle = sc;
      c.beginPath(); c.moveTo(x - s, y - s); c.lineTo(x + s, y + s); c.moveTo(x + s, y - s); c.lineTo(x - s, y + s); c.stroke();
    });
  }
  function text(c, t, s, x, y, color, size, align, weight) {
    c.font = (weight || 600) + ' ' + Math.max(8, Math.round(size)) + 'px ' + t.font;
    c.textAlign = align || 'left'; c.textBaseline = 'middle'; c.fillStyle = color;
    c.fillText(s, x, y);
    c.textAlign = 'left';
  }
  function onWidth(el, fn) {
    if (!window.ResizeObserver) return { disconnect() {} };
    let last = -1;
    const ro = new ResizeObserver(() => { const w = el.clientWidth; if (w !== last) { last = w; fn(); } });
    ro.observe(el);
    return ro;
  }
  function whenSeen(el, cb) {
    if (!('IntersectionObserver' in window)) { cb(); return { disconnect() {} }; }
    const io = new IntersectionObserver(es => { if (es.some(e => e.isIntersecting)) { io.disconnect(); cb(); } }, { threshold: 0.35 });
    io.observe(el);
    return io;
  }
  function scatter(cv, t, X, lab, C, opts) {
    const A = fit(cv, opts.ratio || 1.25, opts.cap || 17);
    if (!A) return null;
    const c = A.ctx, m = isoMap(A.w, A.h, opts.box, A.fs * 0.5), r = Math.max(2.4, A.fs * (opts.r || 0.2));
    for (let i = 0; i < X.length; i++) dot(c, m.X(X[i][0]), m.Y(X[i][1]), r, lab ? t.pal[lab[i] % t.pal.length] : t.ink2);
    if (opts.trails) opts.trails.forEach((tr, j) => {
      c.strokeStyle = t.pal[j % t.pal.length]; c.lineWidth = 1.6; c.setLineDash([4, 3]);
      c.beginPath(); tr.forEach((q, i) => i ? c.lineTo(m.X(q[0]), m.Y(q[1])) : c.moveTo(m.X(q[0]), m.Y(q[1]))); c.stroke();
      c.setLineDash([]);
    });
    if (C) C.forEach((q, j) => cross(c, m.X(q[0]), m.Y(q[1]), A.fs * 0.5, t.pal[j % t.pal.length], t.surface));
    return A;
  }

  /* =====================================================================
     c5wcss: Lloyd's algorithm with its objective plotted after every half step
     ===================================================================== */
  W.c5wcss = function (el) {
    const id = 'c5a' + (++uid), X = blobData(19, WCSS_SPECS), K = 4, box = boundsOf(X, 0.04);
    let seed = 1, trace = [], at = 0, timer = 0, dead = false, seen = null, usePP = false;
    el.classList.add('c5a');
    el.innerHTML = `
      <div class="bench-h"><b>${el.dataset.title || 'k-means and its objective'}</b><span class="c5a-hint">${X.length} points, k = ${K}. Every step can only lower the within-cluster sum of squares (WCSS).</span></div>
      <div class="bench-b">
        <div class="c5a-stack"><canvas class="c5a-pts" aria-label="The points colored by their current cluster, the centroids as crosses and their paths as dashed lines"></canvas></div>
        <div class="panel">
          <div><div class="mini">WCSS after each step</div><canvas class="c5a-curve" aria-label="WCSS after each assign step and each update step"></canvas>
          <div class="c5a-key"><span><i style="background:var(--p-blue)"></i>after assign</span><span><i style="background:var(--p-orange)"></i>after update</span></div></div>
          <div class="metrics"><div><span>Iteration</span><b>–</b></div><div><span>WCSS</span><b>–</b></div><div><span>Points moved</span><b>–</b></div></div>
          <div class="c5a-note" aria-live="polite"></div>
          <div class="btns"><button type="button" class="btn primary" data-a="play">Replay</button><button type="button" class="btn" data-a="new">New start</button><label class="chk"><input type="checkbox" id="${id}pp"> k-means++</label></div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s);
    const cvP = $('.c5a-pts'), cvC = $('.c5a-curve'), M = el.querySelectorAll('.metrics b'), note = $('.c5a-note');
    function build() {
      const r = mulberry32(seed * 7919 + (usePP ? 1 : 0));
      trace = lloydTrace(X, usePP ? kppInit(X, K, r) : randomInit(X, K, r));
      at = 0;
    }
    function drawCurve(t) {
      const A = fit(cvC, 2.4, 7.5);
      if (!A) return;
      const c = A.ctx, pl = A.fs * 2.9, pr = A.fs * 0.6, pt = A.fs * 0.6, pb = A.fs * 1.4;
      const pw = A.w - pl - pr, ph = A.h - pt - pb, steps = trace.slice(1), maxJ = steps[0].J, nS = Math.max(8, steps.length);
      const Xs = i => pl + (i + 0.5) * pw / nS, Ys = v => pt + (1 - v / maxJ) * ph;
      c.strokeStyle = t.ink2; c.lineWidth = 1;
      c.beginPath(); c.moveTo(pl, pt); c.lineTo(pl, pt + ph); c.lineTo(pl + pw, pt + ph); c.stroke();
      text(c, t, Math.round(maxJ).toString(), pl - 4, pt + 2, t.ink2, A.fs * 0.6, 'right');
      text(c, t, '0', pl - 4, pt + ph, t.ink2, A.fs * 0.6, 'right');
      text(c, t, 'step', pl + pw / 2, A.h - A.fs * 0.4, t.ink2, A.fs * 0.6, 'center');
      const best = steps[steps.length - 1].J;
      c.strokeStyle = t.line; c.setLineDash([4, 3]);
      c.beginPath(); c.moveTo(pl, Ys(best)); c.lineTo(pl + pw, Ys(best)); c.stroke(); c.setLineDash([]);
      c.strokeStyle = t.ink2; c.lineWidth = 1.4; c.beginPath();
      for (let i = 0; i < Math.min(at, steps.length); i++) i ? c.lineTo(Xs(i), Ys(steps[i].J)) : c.moveTo(Xs(i), Ys(steps[i].J));
      c.stroke();
      for (let i = 0; i < Math.min(at, steps.length); i++) dot(c, Xs(i), Ys(steps[i].J), A.fs * 0.24, steps[i].kind === 'assign' ? t.blue : t.orange, t.surface, 1.2);
    }
    function draw() {
      if (dead) return;
      const t = theme(), s = trace[at], trails = [];
      for (let j = 0; j < K; j++) trails.push(trace.slice(0, at + 1).filter(q => q.kind !== 'assign').map(q => q.C[j]));
      scatter(cvP, t, X, s.lab, s.C, { box, trails, ratio: 1.3, r: 0.17, cap: 15.5 });
      drawCurve(t);
      const iter = trace.slice(0, at + 1).filter(q => q.kind === 'assign').length;
      M[0].textContent = iter; M[1].textContent = s.J == null ? '–' : s.J.toFixed(1); M[2].textContent = s.kind === 'assign' ? s.changed : '–';
      const last = trace[trace.length - 1];
      note.innerHTML = s.kind === 'init' ? 'Four centroids placed' + (usePP ? ' by k-means++.' : ' on random data points.') + ' <b>Next:</b> assign every point to its nearest centroid.'
        : at === trace.length - 1 ? '<b>Converged</b> after ' + iter + ' assign steps: no point changed cluster. Final WCSS ' + last.J.toFixed(1) + '.'
        : s.kind === 'assign' ? s.changed + ' points took the color of their nearest centroid. WCSS ' + s.J.toFixed(1) + '. <b>Next:</b> move each centroid to its mean.'
        : 'Centroids moved to the means of their points. WCSS fell to ' + s.J.toFixed(1) + '. <b>Next:</b> reassign.';
    }
    const stop = () => { if (timer) clearInterval(timer); timer = 0; };
    function play() {
      stop(); at = 0;
      if (reduced()) { at = trace.length - 1; draw(); return; }
      draw();
      timer = setInterval(() => {
        if (dead || !el.offsetParent) return stop();
        if (at >= trace.length - 1) return stop();
        at++; draw();
      }, 650);
    }
    $('[data-a=play]').onclick = play;
    $('[data-a=new]').onclick = () => { seed++; build(); play(); };
    $('#' + id + 'pp').onchange = e => { usePP = e.target.checked; build(); play(); };
    build();
    at = reduced() ? trace.length - 1 : 0;
    const ro = onWidth(el, draw);
    draw();
    seen = whenSeen(el, () => { if (!reduced()) play(); });
    return { redraw: draw, onSlide: draw, play, destroy() { dead = true; stop(); ro.disconnect(); seen.disconnect(); } };
  };

  /* =====================================================================
     c5elbow: k from 1 to 8, the elbow curve and the mean silhouette
     ===================================================================== */
  W.c5elbow = function (el) {
    const id = 'c5a' + (++uid), KMAX = 8, cache = {};
    let kind = 'blobs', k = 2, dead = false;
    const get = () => {
      if (!cache[kind]) { const X = elbowData(kind); cache[kind] = { X, rows: elbowTable(X, KMAX, 5, 5), box: boundsOf(X, 0.04) }; }
      return cache[kind];
    };
    el.classList.add('c5a');
    el.innerHTML = `
      <div class="bench-h"><b>${el.dataset.title || 'Choosing k'}</b><span class="c5a-hint">Move k. Where does WCSS stop falling fast? Where is the silhouette highest? Then try data with no groups at all.</span></div>
      <div class="bench-b">
        <div class="c5a-stack"><canvas class="c5a-pts" aria-label="The data colored by the k-means clusters for the chosen k"></canvas></div>
        <div class="panel">
          <div class="c5a-seg" role="group" aria-label="Data set"><button type="button" class="btn" data-d="blobs" aria-pressed="true">Four groups</button><button type="button" class="btn" data-d="uniform" aria-pressed="false">No groups</button></div>
          <div class="ctl"><div class="r"><label for="${id}k">Number of clusters k</label><output></output></div><input id="${id}k" type="range" min="1" max="${KMAX}" step="1" value="${k}"></div>
          <div><div class="mini">WCSS (elbow) and mean silhouette against k</div><canvas class="c5a-curve" aria-label="WCSS and mean silhouette for k from 1 to 8"></canvas>
          <div class="c5a-key"><span><i style="background:var(--p-blue)"></i>WCSS</span><span><i style="background:var(--p-orange)"></i>mean silhouette</span></div></div>
          <div class="metrics"><div><span>WCSS</span><b>–</b></div><div><span>Silhouette</span><b>–</b></div><div><span>Best silhouette at</span><b>–</b></div></div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s);
    const cvP = $('.c5a-pts'), cvC = $('.c5a-curve'), kIn = $('#' + id + 'k'), out = $('.ctl output'), M = el.querySelectorAll('.metrics b');
    function drawCurve(t, rows) {
      const A = fit(cvC, 2.1, 9);
      if (!A) return;
      const c = A.ctx, pl = A.fs * 1.4, pr = A.fs * 1.6, pt = A.fs * 0.6, pb = A.fs * 1.4;
      const pw = A.w - pl - pr, ph = A.h - pt - pb, X = kk => pl + (kk - 1) / (KMAX - 1) * pw, J1 = rows[0].J;
      c.strokeStyle = t.ink2; c.lineWidth = 1;
      c.beginPath(); c.moveTo(pl, pt); c.lineTo(pl, pt + ph); c.lineTo(pl + pw, pt + ph); c.lineTo(pl + pw, pt); c.stroke();
      for (let kk = 1; kk <= KMAX; kk++) text(c, t, String(kk), X(kk), pt + ph + A.fs * 0.6, kk === k ? t.ink : t.ink2, A.fs * 0.62, 'center', kk === k ? 800 : 600);
      text(c, t, 'max', pl - 3, pt + 2, t.blue, A.fs * 0.55, 'right');
      text(c, t, '1', pl + pw + 3, pt + 2, t.orange, A.fs * 0.55);
      text(c, t, '0', pl + pw + 3, pt + ph, t.orange, A.fs * 0.55);
      c.strokeStyle = t.ink; c.setLineDash([3, 3]); c.beginPath(); c.moveTo(X(k), pt); c.lineTo(X(k), pt + ph); c.stroke(); c.setLineDash([]);
      const line = (vals, color) => {
        c.strokeStyle = color; c.lineWidth = 2; c.beginPath();
        let started = false;
        vals.forEach((v, i) => { if (v == null) return; const x = X(i + 1), y = pt + (1 - v) * ph; started ? c.lineTo(x, y) : c.moveTo(x, y); started = true; });
        c.stroke();
        vals.forEach((v, i) => { if (v != null) dot(c, X(i + 1), pt + (1 - v) * ph, A.fs * (i + 1 === k ? 0.32 : 0.2), color, t.surface, 1.2); });
      };
      line(rows.map(r => r.J / J1), t.blue);
      line(rows.map(r => r.s == null ? null : Math.max(0, r.s)), t.orange);
    }
    function draw() {
      if (dead) return;
      const D = get(), t = theme(), row = D.rows[k - 1];
      out.textContent = String(k);
      scatter(cvP, t, D.X, row.lab, row.C, { box: D.box, ratio: 1.15, r: 0.2 });
      drawCurve(t, D.rows);
      let bk = 2;
      for (const r of D.rows) if (r.s != null && r.s > D.rows[bk - 1].s) bk = r.k;
      M[0].textContent = row.J.toFixed(0); M[1].textContent = row.s == null ? 'n/a' : row.s.toFixed(2); M[2].textContent = 'k = ' + bk;
    }
    kIn.addEventListener('input', () => { k = +kIn.value; draw(); });
    el.querySelectorAll('[data-d]').forEach(b => b.onclick = () => {
      kind = b.dataset.d;
      el.querySelectorAll('[data-d]').forEach(q => q.setAttribute('aria-pressed', String(q === b)));
      draw();
    });
    const ro = onWidth(el, draw);
    draw();
    return { redraw: draw, onSlide: draw, destroy() { dead = true; ro.disconnect(); } };
  };

  /* =====================================================================
     c5quant: k-means on pixel colors
     ===================================================================== */
  W.c5quant = function (el) {
    const id = 'c5a' + (++uid), PW = 120, PH = 80, px = picture(PW, PH), KS = [2, 4, 8, 16, 32, 64], cache = {};
    let ki = 2, dead = false;
    const nColors = new Set(px.map(c => c.map(Math.round).join(','))).size;
    el.classList.add('c5a');
    el.innerHTML = `
      <div class="bench-h"><b>${el.dataset.title || 'Color quantization'}</b><span class="c5a-hint">Every pixel is a point in 3-D color space (red, green, blue). k-means groups the colors; each pixel is then painted with its centroid.</span></div>
      <div class="bench-b">
        <div class="c5a-stack">
          <div class="c5a-pics"><figure><canvas class="c5a-orig" aria-label="The original picture"></canvas><figcaption>Original: ${nColors.toLocaleString()} colors</figcaption></figure>
          <figure><canvas class="c5a-q" aria-label="The picture painted with k colors"></canvas><figcaption class="c5a-qcap"></figcaption></figure></div>
          <div><div class="mini">The k colors (the centroids)</div><div class="c5a-pal"></div></div>
        </div>
        <div class="panel">
          <div class="ctl"><div class="r"><label for="${id}k">Number of colors k</label><output></output></div><input id="${id}k" type="range" min="0" max="${KS.length - 1}" step="1" value="${ki}"></div>
          <div class="metrics"><div><span>Bits per pixel</span><b>–</b></div><div><span>Size vs. 24-bit</span><b>–</b></div><div><span>Color error (RMS)</span><b>–</b></div></div>
          <div class="c5a-note">Storing a pixel takes 24 bits in full color but only log<sub>2</sub> k bits as an index into the table of k colors. Small k: big savings, visible bands. Where does the picture start to look right?</div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s);
    const cvO = $('.c5a-orig'), cvQ = $('.c5a-q'), kIn = $('#' + id + 'k'), out = $('.ctl output'), M = el.querySelectorAll('.metrics b'), pal = $('.c5a-pal'), qcap = $('.c5a-qcap');
    function paint(cv, colorOf) {
      if (!cv.offsetParent || !cv.clientWidth) return;
      const w = cv.clientWidth, h = Math.round(w * PH / PW);
      cv.style.height = h + 'px';
      cv.width = PW; cv.height = PH;
      const c = cv.getContext('2d'), img = c.createImageData(PW, PH);
      for (let i = 0; i < px.length; i++) { const q = colorOf(i); img.data[4 * i] = q[0]; img.data[4 * i + 1] = q[1]; img.data[4 * i + 2] = q[2]; img.data[4 * i + 3] = 255; }
      c.putImageData(img, 0, 0);
    }
    function draw() {
      if (dead) return;
      const k = KS[ki];
      if (!cache[k]) cache[k] = quantize(px, k, 3);
      const Q = cache[k], bits = Math.log2(k);
      out.textContent = String(k);
      paint(cvO, i => px[i]);
      paint(cvQ, i => Q.C[Q.lab[i]]);
      qcap.textContent = 'k-means with k = ' + k;
      pal.classList.toggle('dense', Q.C.length > 32);
      pal.innerHTML = Q.C.map(c => `<span style="background:rgb(${c.map(Math.round).join(',')})"></span>`).join('');
      M[0].textContent = bits.toFixed(0); M[1].textContent = Math.round(100 * bits / 24) + '%'; M[2].textContent = Q.rmse.toFixed(1);
    }
    kIn.addEventListener('input', () => { ki = +kIn.value; draw(); });
    const ro = onWidth(el, draw);
    draw();
    return { redraw: draw, onSlide: draw, destroy() { dead = true; ro.disconnect(); } };
  };
})();
