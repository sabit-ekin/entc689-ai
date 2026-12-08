/* Simulations for Section 9.4, physics-informed neural networks.
     Widgets.c9pinn  a damped spring-mass system u'' + c u' + k u = 0 with u(0) = 1, u'(0) = 0.
                     Two small networks train side by side on the same few measurements:
                     one on the data alone, one on the data plus the physics loss
                     (the equation residual at collocation points and the starting conditions).
                     data-mode="forward" (default): known damping; sliders for the physics weight,
                       the number of measurements, how far they reach and the collocation points.
                     data-mode="inverse": the damping c is unknown and learned with the network
                       from noisy measurements; a strip shows the estimate step by step.
   The network has one hidden layer of tanh units, u(t) = sum_j v_j tanh(w_j t + b_j) + c0,
   so u'(t) and u''(t) have closed forms and every gradient is written out by hand
   (no automatic differentiation in the browser).
   Contract: Widgets.NAME(el, ctx) -> { redraw(), onSlide(), play(), destroy() }.
   The math lives in plain functions on window.C9P so it can be tested without a DOM
   (in node: require this file; it exports C9P). */
(function () {
  'use strict';
  const root = typeof window !== 'undefined' ? window : globalThis;
  const HAS_DOM = typeof document !== 'undefined';
  const W = (root.Widgets = root.Widgets || {});
  const P = (root.C9P = {});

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
  function normals(rand) {
    let spare = null;
    return function () {
      if (spare !== null) { const s = spare; spare = null; return s; }
      let u = 0, v = 0;
      while (u <= 1e-12) u = rand();
      v = rand();
      const r = Math.sqrt(-2 * Math.log(u));
      spare = r * Math.sin(2 * Math.PI * v);
      return r * Math.cos(2 * Math.PI * v);
    };
  }

  // the system of the section: mass 1, spring constant K, damping C, released from u = 1 at rest
  P.K = 225; P.C = 3; P.T = 1;
  // exact solution of u'' + c u' + k u = 0, u(0) = 1, u'(0) = 0 (underdamped)
  P.truth = function (t, c, k) {
    c = c == null ? P.C : c; k = k == null ? P.K : k;
    const d = c / 2, w = Math.sqrt(k - d * d);
    return Math.exp(-d * t) * (Math.cos(w * t) + (d / w) * Math.sin(w * t));
  };
  P.linspace = function (a, b, n) {
    const out = new Float64Array(n);
    for (let i = 0; i < n; i++) out[i] = n === 1 ? a : a + (b - a) * i / (n - 1);
    return out;
  };
  // n measurements evenly spaced on [0, reach], with Gaussian noise of standard deviation noise
  P.data = function (n, reach, noise, seed) {
    const t = P.linspace(0, reach, n), u = new Float64Array(n);
    const g = normals(mulberry32(seed == null ? 7 : seed));
    for (let i = 0; i < n; i++) u[i] = P.truth(t[i]) + (noise || 0) * g();
    return { t, u };
  };

  // a network with H tanh units; the same seed gives the same starting weights
  P.net = function (H, seed, learnC) {
    const rand = mulberry32(seed == null ? 3 : seed), g = normals(rand);
    const n = { H, w: new Float64Array(H), b: new Float64Array(H), v: new Float64Array(H), c0: 0, cc: learnC ? 0 : null, it: 0 };
    for (let j = 0; j < H; j++) {
      n.w[j] = g() * (1 + 24 * j / Math.max(1, H - 1)) / 5;   // spread of input scales, so some units can oscillate fast
      n.b[j] = -3 + 6 * rand();
      n.v[j] = 0.3 * g();
    }
    const z = () => ({ w: new Float64Array(H), b: new Float64Array(H), v: new Float64Array(H), c0: 0, cc: 0 });
    n.m = z(); n.s = z();
    return n;
  };
  // u, u' and u'' of the network at t
  P.evalNet = function (n, t) {
    let u = n.c0, du = 0, d2 = 0;
    for (let j = 0; j < n.H; j++) {
      const s = Math.tanh(n.w[j] * t + n.b[j]), s1 = 1 - s * s, s2 = -2 * s * s1;
      u += n.v[j] * s; du += n.v[j] * n.w[j] * s1; d2 += n.v[j] * n.w[j] * n.w[j] * s2;
    }
    return [u, du, d2];
  };
  // residual of the equation, divided by k so it is on the scale of u
  P.residual = function (n, t, c, k) {
    const [u, du, d2] = P.evalNet(n, t);
    return (d2 + c * du + k * u) / k;
  };

  // Loss and its gradient.  L = data MSE + lam * (residual MSE at the collocation points + u(0) error^2 + u'(0) error^2)
  // opts: { data: {t, u}, colloc: Float64Array, lam, c (known damping), k, ic: true }
  P.lossGrad = function (n, opts) {
    const H = n.H, w = n.w, b = n.b, v = n.v;
    const g = { w: new Float64Array(H), b: new Float64Array(H), v: new Float64Array(H), c0: 0, cc: 0 };
    const k = opts.k, c = n.cc == null ? opts.c : n.cc, lam = opts.lam;
    let Ld = 0, Lr = 0, Lic = 0;
    // data term
    const td = opts.data.t, ud = opts.data.u, nd = td.length;
    for (let i = 0; i < nd; i++) {
      const t = td[i];
      let u = n.c0;
      const S = new Float64Array(H);
      for (let j = 0; j < H; j++) { S[j] = Math.tanh(w[j] * t + b[j]); u += v[j] * S[j]; }
      const e = u - ud[i];
      Ld += e * e / nd;
      const a = 2 * e / nd;
      g.c0 += a;
      for (let j = 0; j < H; j++) {
        const s = S[j], s1 = 1 - s * s;
        g.v[j] += a * s; g.b[j] += a * v[j] * s1; g.w[j] += a * v[j] * s1 * t;
      }
    }
    if (lam > 0) {
      // starting conditions u(0) = 1 and u'(0) = 0
      if (opts.ic !== false) {
        let u0 = n.c0, du0 = 0;
        for (let j = 0; j < H; j++) { const s = Math.tanh(b[j]), s1 = 1 - s * s; u0 += v[j] * s; du0 += v[j] * w[j] * s1; }
        const e0 = u0 - 1, e1 = du0;
        Lic = e0 * e0 + e1 * e1;
        g.c0 += lam * 2 * e0;
        for (let j = 0; j < H; j++) {
          const s = Math.tanh(b[j]), s1 = 1 - s * s, s2 = -2 * s * s1;
          g.v[j] += lam * (2 * e0 * s + 2 * e1 * w[j] * s1);
          g.b[j] += lam * (2 * e0 * v[j] * s1 + 2 * e1 * v[j] * w[j] * s2);
          g.w[j] += lam * 2 * e1 * v[j] * s1;
        }
      }
      // equation residual at the collocation points
      const tc = opts.colloc, nc = tc.length;
      for (let i = 0; i < nc; i++) {
        const t = tc[i];
        let u = n.c0, du = 0, d2 = 0;
        const S = new Float64Array(H), S1 = new Float64Array(H), S2 = new Float64Array(H), S3 = new Float64Array(H);
        for (let j = 0; j < H; j++) {
          const s = Math.tanh(w[j] * t + b[j]), s1 = 1 - s * s, s2 = -2 * s * s1, s3 = -2 * s1 * s1 + 4 * s * s * s1;
          S[j] = s; S1[j] = s1; S2[j] = s2; S3[j] = s3;
          u += v[j] * s; du += v[j] * w[j] * s1; d2 += v[j] * w[j] * w[j] * s2;
        }
        const r = (d2 + c * du + k * u) / k;
        Lr += r * r / nc;
        const a = lam * 2 * r / nc / k;          // d(lam * r^2 / nc) / d(k r)
        g.c0 += a * k;
        if (n.cc != null) g.cc += a * du;
        for (let j = 0; j < H; j++) {
          const W1 = w[j], s = S[j], s1 = S1[j], s2 = S2[j], s3 = S3[j];
          g.v[j] += a * (W1 * W1 * s2 + c * W1 * s1 + k * s);
          g.b[j] += a * v[j] * (W1 * W1 * s3 + c * W1 * s2 + k * s1);
          g.w[j] += a * v[j] * (2 * W1 * s2 + W1 * W1 * s3 * t + c * (s1 + W1 * s2 * t) + k * s1 * t);
        }
      }
    }
    return { L: Ld + lam * (Lr + Lic), Ld, Lr, Lic, g };
  };

  // one Adam step with a learning rate that decays from 1e-2 to 5e-4 over P.STEPS steps
  P.STEPS = 30000;
  P.lr = i => 1e-2 * Math.pow(5e-4 / 1e-2, Math.min(i, P.STEPS) / P.STEPS);
  P.step = function (n, opts) {
    const res = P.lossGrad(n, opts), g = res.g;
    const i = ++n.it, lr = P.lr(i), b1 = 0.9, b2 = 0.999, c1 = 1 - Math.pow(b1, i), c2 = 1 - Math.pow(b2, i);
    const upd = (key) => {
      const p = n[key], m = n.m[key], s = n.s[key], gr = g[key];
      for (let j = 0; j < p.length; j++) {
        m[j] = b1 * m[j] + (1 - b1) * gr[j];
        s[j] = b2 * s[j] + (1 - b2) * gr[j] * gr[j];
        p[j] -= lr * (m[j] / c1) / (Math.sqrt(s[j] / c2) + 1e-8);
      }
    };
    upd('w'); upd('b'); upd('v');
    const sc = (key) => {
      n.m[key] = b1 * n.m[key] + (1 - b1) * g[key];
      n.s[key] = b2 * n.s[key] + (1 - b2) * g[key] * g[key];
      n[key] -= lr * (n.m[key] / c1) / (Math.sqrt(n.s[key] / c2) + 1e-8);
    };
    sc('c0');
    if (n.cc != null) sc('cc');
    return res;
  };
  // root-mean-square distance from the exact solution on [0, T]
  P.error = function (n) {
    let s = 0;
    const m = 201;
    for (let i = 0; i < m; i++) { const t = P.T * i / (m - 1), e = P.evalNet(n, t)[0] - P.truth(t); s += e * e; }
    return Math.sqrt(s / m);
  };

  if (typeof module !== 'undefined' && module.exports) module.exports = P;
  if (!HAS_DOM) return;

  /* =====================================================================
     DOM
     ===================================================================== */
  const G = root.GD;
  const CSS = `
.c9b .bench-h b { flex: 0 1 auto; min-width: 0; }
.c9b [hidden] { display: none !important; }
.c9b-hint { flex: 1 1 18em; font: 400 .78em/1.4 var(--ui); color: var(--ink-2); }
.c9b canvas { display: block; width: 100%; outline: 1px solid var(--line); outline-offset: -1px; background: var(--surface); }
.c9b canvas + canvas { margin-top: .5em; }
.c9b .metrics b { display: block; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-variant-numeric: tabular-nums; }
.c9b-note { font: 400 .8em/1.45 var(--ui); color: var(--ink-2); min-height: 5.9em; }
.c9b-live { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); white-space: nowrap; }
.c9b-note b { color: var(--ink); }
.c9b .ctl.c9b-off { opacity: .45; }
`;
  if (!document.getElementById('c9b-css')) {
    const s = document.createElement('style');
    s.id = 'c9b-css'; s.textContent = CSS;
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
  const theme = () => ({
    ink: css('--ink'), ink2: css('--ink-2'), line: css('--line'), sunk: css('--sunk'), surface: css('--surface'),
    pinn: css('--p-blue'), plain: css('--p-orange'), pinnSoft: css('--p-blue-soft'), dataSoft: css('--p-gold-soft'), gold: css('--p-gold'),
    font: css('--ui') || 'sans-serif', mono: css('--mono') || 'monospace'
  });
  const fmt = (v, d) => (isFinite(v) ? v.toFixed(d).replace('-', '−') : '∞');
  let uid = 0;

  function fit(cv, ratio, capEm) {
    if (!cv.offsetParent) return null;
    const w = cv.clientWidth;
    if (!w) return null;
    const fs = parseFloat(getComputedStyle(cv).fontSize) || 16;
    const h = Math.max(40, Math.round(Math.min(w / ratio, fs * capEm)));
    cv.style.height = h + 'px';
    const dpr = Math.min(2, root.devicePixelRatio || 1);
    const pw = Math.round(w * dpr), ph = Math.round(h * dpr);
    if (cv.width !== pw || cv.height !== ph) { cv.width = pw; cv.height = ph; }
    const c = cv.getContext('2d');
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    c.clearRect(0, 0, w, h);
    return { c, w, h, fs };
  }
  function label(A, t, s, x, y, color, align, size, weight, base) {
    const c = A.c;
    c.font = `${weight || 600} ${Math.max(9, Math.round(A.fs * (size || 0.68)))}px ${t.font}`;
    c.textAlign = align || 'left'; c.textBaseline = base || 'middle';
    c.fillStyle = color; c.fillText(s, x, y);
  }

  W.c9pinn = function (el) {
    const inverse = el.dataset.mode === 'inverse';
    el.textContent = '';
    el.classList.add('c9b');
    const n0 = ++uid, id = s => `c9pinn${n0}-${s}`;
    const head = mk('div', 'bench-h'), hb = mk('b');
    hb.textContent = el.dataset.title || 'Playground · Physics-informed neural network';
    head.append(hb, mk('span', 'c9b-hint', inverse
      ? 'The damping is unknown. The network learns the motion and the damping together.'
      : 'Two networks, the same measurements. Only the blue one is told the equation.'));
    const body = mk('div', 'bench-b'), vis = mk('div'), panel = mk('div', 'panel');
    body.append(vis, panel); el.append(head, body);
    const cv = mk('canvas');
    cv.setAttribute('role', 'img');
    vis.append(cv);
    let cvC = null;
    if (inverse) { cvC = mk('canvas'); cvC.setAttribute('role', 'img'); cvC.setAttribute('aria-label', 'The damping estimate after each training step, with the true value as a dashed line.'); vis.append(cvC); }

    const S = {
      lamI: 4, nd: inverse ? 15 : 10, reach: inverse ? 1 : 0.36, nc: 60, noise: inverse ? 0.05 : 0,
      running: false, raf: 0, nets: null, data: null, colloc: null, cHist: []
    };
    const LAMS = [0, 0.001, 0.01, 0.1, 1, 10];
    const lam = () => LAMS[S.lamI];

    function slider(key, text, o, onInput) {
      const box = mk('div', 'ctl'), r = mk('div', 'r'), lab = mk('label', null, text), out = mk('output'), inp = mk('input');
      inp.type = 'range'; inp.id = id(key);
      lab.htmlFor = inp.id; out.setAttribute('for', inp.id);
      inp.min = o.min; inp.max = o.max; inp.step = o.step; inp.value = o.value;
      const show = () => { out.textContent = o.fmt(+inp.value); };
      inp.addEventListener('input', () => { show(); onInput(+inp.value); });
      show();
      r.append(lab, out); box.append(r, inp); panel.append(box);
      return { inp, box, set(v) { inp.value = v; show(); } };
    }
    const sl = {};
    if (!inverse) sl.lam = slider('lam', 'Physics weight λ', { min: 0, max: 5, step: 1, value: S.lamI, fmt: v => (LAMS[v] === 0 ? '0 (off)' : String(LAMS[v])) }, v => { S.lamI = v; reset(); });
    sl.nd = slider('nd', 'Measurements', { min: 2, max: 20, step: 1, value: S.nd, fmt: v => String(v) }, v => { S.nd = v; reset(); });
    sl.reach = slider('reach', 'Measured up to t', { min: 0.2, max: 1, step: 0.02, value: S.reach, fmt: v => v.toFixed(2) + ' s' }, v => { S.reach = v; reset(); });
    if (inverse) sl.noise = slider('noise', 'Noise standard deviation', { min: 0, max: 0.2, step: 0.01, value: S.noise, fmt: v => v.toFixed(2) }, v => { S.noise = v; reset(); });
    else sl.nc = slider('nc', 'Collocation points', { min: 2, max: 60, step: 1, value: S.nc, fmt: v => String(v) }, v => { S.nc = v; reset(); });

    const btns = mk('div', 'btns');
    const bTrain = mk('button', 'btn primary', 'Train'), bReset = mk('button', 'btn', 'Reset');
    bTrain.type = bReset.type = 'button'; bTrain.id = id('train'); bReset.id = id('reset');
    btns.append(bTrain, bReset); panel.append(btns);
    const met = mk('div', 'metrics');
    const tiles = (inverse ? ['Steps', 'Damping c', 'Error'] : ['Steps', 'Error, data only', 'Error, with physics']).map(l => {
      const d = mk('div'), s = mk('span'), b = mk('b', null, '–'); s.textContent = l; d.append(s, b); met.append(d); return b;
    });
    panel.append(met);
    const note = mk('div', 'c9b-note'); panel.append(note);
    // screen readers hear state changes only (start, pause, done), not every step count
    const live = mk('div', 'c9b-live'); live.setAttribute('aria-live', 'polite'); panel.append(live);
    const say = msg => { live.textContent = msg; };

    function reset() {
      stop();
      S.data = P.data(S.nd, S.reach, S.noise, 7);
      S.colloc = P.linspace(0, P.T, inverse ? 60 : S.nc);
      S.nets = inverse ? [P.net(32, 1, true)] : [P.net(32, 1, false), P.net(32, 1, false)];
      S.cHist = inverse ? [0] : [];
      S.done = false;
      bTrain.textContent = 'Train';
      say('');
      draw();
    }
    const optsFor = (i) => ({
      data: S.data, colloc: S.colloc, k: P.K, c: P.C,
      lam: inverse ? 1 : (i === 0 ? 0 : lam())
    });
    function stepAll(m) {
      for (let s = 0; s < m && S.nets[0].it < P.STEPS; s++) {
        S.nets.forEach((n, i) => P.step(n, optsFor(i)));
        if (inverse && S.nets[0].it % 100 === 0) S.cHist.push(S.nets[0].cc);
      }
      if (S.nets[0].it >= P.STEPS) S.done = true;
    }
    function stop() {
      S.running = false;
      if (S.raf) { cancelAnimationFrame(S.raf); clearTimeout(S.raf); S.raf = 0; }
      if (!S.done) bTrain.textContent = S.nets && S.nets[0].it > 0 ? 'Continue' : 'Train';
    }
    function finished() {
      S.running = false; S.raf = 0; bTrain.textContent = 'Done';
      say('Training finished. ' + (inverse ? `Damping estimate ${fmt(S.nets[0].cc, 2)}.` : `Errors: data only ${fmt(P.error(S.nets[0]), 3)}` + (lam() > 0 ? `, with physics ${fmt(P.error(S.nets[1]), 3)}.` : '.')));
    }
    function frame() {
      if (!S.running) return;
      if (!cv.offsetParent) { stop(); return; }
      // as many steps as fit in about 14 ms, so a fast machine finishes in a few seconds
      const t0 = performance.now();
      do stepAll(20); while (!S.done && performance.now() - t0 < 14);
      draw();
      if (S.done) { finished(); return; }
      S.raf = requestAnimationFrame(frame);
    }
    // reduced motion: train in chunks without animation, draw once at the end
    function chunk() {
      if (!S.running) return;
      if (!cv.offsetParent) { stop(); return; }
      const t0 = performance.now();
      do stepAll(20); while (!S.done && performance.now() - t0 < 12);
      if (S.done) { draw(); finished(); return; }
      bTrain.textContent = 'Training… ' + Math.round(100 * S.nets[0].it / P.STEPS) + ' %';
      updateText();
      S.raf = setTimeout(chunk, 0);
    }
    function run() {
      if (S.done) return;
      if (S.running) { stop(); draw(); say('Paused.'); return; }
      S.running = true;
      say('Training started.');
      if (reduced()) { S.raf = setTimeout(chunk, 0); return; }
      bTrain.textContent = 'Pause';
      S.raf = requestAnimationFrame(frame);
    }
    bTrain.addEventListener('click', run);
    bReset.addEventListener('click', reset);

    function draw() {
      const t = theme();
      const A = fit(cv, inverse ? 2.3 : 1.75, inverse ? 13 : 17.5);
      updateText();
      if (!A) return;
      const c = A.c, fs = A.fs;
      const L = 2.4 * fs, R = A.w - 0.7 * fs, T0 = 1.9 * fs, B = A.h - 1.9 * fs;
      const YM = 1.6;
      const X = tt => L + (R - L) * tt / P.T, Y = u => T0 + (B - T0) * (YM - Math.max(-YM, Math.min(YM, u))) / (2 * YM);
      // measured stretch
      c.fillStyle = t.dataSoft; c.fillRect(X(0), T0, X(S.reach) - X(0), B - T0);
      // axes
      c.strokeStyle = t.line; c.lineWidth = 1;
      c.beginPath(); c.moveTo(L, Y(0)); c.lineTo(R, Y(0)); c.moveTo(L, T0); c.lineTo(L, B); c.stroke();
      for (let k = 0; k <= 5; k++) label(A, t, k === 5 ? '1.0 s' : (k * 0.2).toFixed(1), X(k * 0.2), B + 0.75 * fs, t.ink2, k === 5 ? 'right' : 'center', 0.62, 500);
      [-1, 0, 1].forEach(u => label(A, t, String(u).replace('-', '−'), L - 0.4 * fs, Y(u), t.ink2, 'right', 0.62, 500));
      label(A, t, 'u', L - 1.6 * fs, T0 - 0.9 * fs, t.ink2, 'left', 0.7, 700);
      // exact solution
      const M = 240;
      c.save(); c.setLineDash([5, 4]); c.strokeStyle = t.ink2; c.lineWidth = 1.5;
      c.beginPath();
      for (let i = 0; i <= M; i++) { const tt = P.T * i / M, y = Y(P.truth(tt)); i ? c.lineTo(X(tt), y) : c.moveTo(X(tt), y); }
      c.stroke(); c.restore();
      // collocation points
      const pinnOn = inverse || lam() > 0;
      if (pinnOn) {
        c.fillStyle = t.pinn;
        S.colloc.forEach(tt => { const x = X(tt); c.beginPath(); c.moveTo(x, B - 0.2 * fs); c.lineTo(x - 0.25 * fs, B + 0.18 * fs); c.lineTo(x + 0.25 * fs, B + 0.18 * fs); c.closePath(); c.fill(); });
      }
      // networks
      const curve = (n, color, width) => {
        c.save(); c.strokeStyle = color; c.lineWidth = width; c.lineJoin = 'round';
        c.beginPath(); c.rect(L, T0 - 2, R - L, B - T0 + 4); c.clip();
        c.beginPath();
        for (let i = 0; i <= M; i++) { const tt = P.T * i / M, y = Y(P.evalNet(n, tt)[0]); i ? c.lineTo(X(tt), y) : c.moveTo(X(tt), y); }
        c.stroke(); c.restore();
      };
      if (inverse) curve(S.nets[0], t.pinn, 2.6);
      else { curve(S.nets[0], t.plain, 2.4); if (pinnOn) curve(S.nets[1], t.pinn, 2.6); }
      // measurements
      for (let i = 0; i < S.data.t.length; i++) {
        c.beginPath(); c.arc(X(S.data.t[i]), Y(S.data.u[i]), 0.28 * fs, 0, 2 * Math.PI);
        c.fillStyle = t.ink; c.fill(); c.lineWidth = 1.5; c.strokeStyle = t.surface; c.stroke();
      }
      // legend
      let lx = L + 0.3 * fs;
      const item = (color, text, dash) => {
        c.save(); c.strokeStyle = color; c.lineWidth = 2.4; c.setLineDash(dash || []);
        c.beginPath(); c.moveTo(lx, 0.85 * fs); c.lineTo(lx + 1.3 * fs, 0.85 * fs); c.stroke(); c.restore();
        label(A, t, text, lx + 1.6 * fs, 0.85 * fs, t.ink, 'left', 0.64, 600);
        c.font = `600 ${Math.max(9, Math.round(fs * 0.64))}px ${t.font}`;
        lx += 1.6 * fs + c.measureText(text).width + 0.9 * fs;
      };
      const narrow = A.w < 440;   // phones: shorter legend
      item(t.ink2, 'exact', [5, 4]);
      if (!inverse) item(t.plain, narrow ? 'data' : 'data only');
      if (pinnOn) item(t.pinn, inverse ? 'network' : (narrow ? 'physics' : 'with physics'));
      label(A, t, 'measured', X(Math.min(S.reach, P.T)) - 0.3 * fs, T0 + 0.6 * fs, t.ink2, 'right', 0.6, 600);
      const lab = inverse
        ? `Damped oscillation, ${S.nd} noisy measurements up to t = ${S.reach.toFixed(2)} s, network curve after ${S.nets[0].it} training steps.`
        : `Damped oscillation, exact curve dashed, ${S.nd} measurements up to t = ${S.reach.toFixed(2)} s. Data-only network in orange${pinnOn ? ', physics-informed network in blue' : ''}, after ${S.nets[0].it} training steps.`;
      cv.setAttribute('aria-label', lab);
      if (inverse) drawC(t);
    }
    function drawC(t) {
      const A = fit(cvC, 4.6, 6.4);
      if (!A) return;
      const c = A.c, fs = A.fs;
      const L = 2.4 * fs, R = A.w - 0.7 * fs, T0 = 0.6 * fs, B = A.h - 1.3 * fs;
      // the axis always shows 0 and the true value, and grows to fit whatever the estimate does
      const lo = Math.min(0, Math.floor(Math.min(...S.cHist))), hi = Math.max(8, Math.ceil(Math.max(...S.cHist)));
      const X = i => L + (R - L) * i / (P.STEPS / 100), Y = v => T0 + (B - T0) * (hi - v) / (hi - lo);
      c.strokeStyle = t.line; c.lineWidth = 1;
      c.beginPath(); c.moveTo(L, B); c.lineTo(R, B); c.moveTo(L, T0); c.lineTo(L, B); c.stroke();
      [lo, 0, P.C, hi].filter((v, i, a) => a.indexOf(v) === i).forEach(v => label(A, t, String(v).replace('-', '−'), L - 0.4 * fs, Y(v), t.ink2, 'right', 0.6, 500));
      label(A, t, 'training steps →', R, B + 0.65 * fs, t.ink2, 'right', 0.6, 600);
      label(A, t, 'damping estimate c', L + 0.4 * fs, B + 0.65 * fs, t.ink2, 'left', 0.6, 600);
      c.save(); c.setLineDash([5, 4]); c.strokeStyle = t.ink2; c.lineWidth = 1.4;
      c.beginPath(); c.moveTo(L, Y(P.C)); c.lineTo(R, Y(P.C)); c.stroke(); c.restore();
      label(A, t, 'true c = 3', R - 0.2 * fs, Y(P.C) - 0.55 * fs, t.ink2, 'right', 0.6, 600);
      c.strokeStyle = t.pinn; c.lineWidth = 2.2; c.beginPath();
      S.cHist.forEach((v, i) => { i ? c.lineTo(X(i), Y(v)) : c.moveTo(X(i), Y(v)); });
      c.stroke();
    }
    function updateText() {
      const n = S.nets[0], it = n.it;
      tiles[0].textContent = it.toLocaleString('en-US');
      if (inverse) {
        tiles[1].textContent = fmt(n.cc, 2);
        tiles[2].textContent = it ? fmt(P.error(n), 3) : '–';
      } else {
        tiles[1].textContent = it ? fmt(P.error(S.nets[0]), 3) : '–';
        tiles[2].textContent = it && lam() > 0 ? fmt(P.error(S.nets[1]), 3) : '–';
      }
      let s;
      if (!it) s = inverse
        ? 'Start: the damping guess is <b>c = 0</b>. The network must explain the measurements and obey u″ + c u′ + 225 u = 0, with c free. Press <b>Train</b>.'
        : (lam() > 0 ? 'Both networks start from the same weights. Press <b>Train</b> and watch what each does to the right of the shaded, measured stretch.' : 'λ = 0: the physics is switched off, so both networks are the same plain network. Press <b>Train</b>.');
      else if (inverse) s = `After ${it.toLocaleString('en-US')} steps the damping estimate is <b>${fmt(n.cc, 2)}</b> (true value 3). ` + (S.done ? 'Error is the RMS distance from the exact curve on 0 to 1 s.' : '');
      else if (S.done) s = lam() > 0 ? 'Done. Compare the two curves to the right of the shaded stretch, and the two error tiles. Does the physics help with these settings?' : 'Done. With no physics the network only knows the measured points; past them it guesses.';
      else s = 'Training… Error is the RMS distance from the exact curve over the whole 0 to 1 s.';
      note.innerHTML = s;
    }

    reset();
    const ro = root.ResizeObserver ? new ResizeObserver(() => { if (!S.running) draw(); }) : null;
    if (ro) ro.observe(vis);
    return { redraw: draw, onSlide: draw, play: run, destroy() { stop(); if (ro) ro.disconnect(); } };
  };
})();
