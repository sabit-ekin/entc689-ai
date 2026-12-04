/* Chapter 12, section 12.1 (what generative models learn).
     Widgets.c12fit   fit a density to 1-D data (one Gaussian, a two-Gaussian mixture, or a kernel density
                      estimate with a bandwidth slider), then sample from it; log-likelihoods and gap metric
     Widgets.c12kl    one Gaussian q against a two-peak target p: forward KL(p||q) and reverse KL(q||p),
                      with buttons that move q to the best fit under each
     Widgets.c12push  animation: points drawn from a 2-D Gaussian are carried by a fixed function g to a
                      spiral, a ring or two moons (noise in, data out)
   Contract: Widgets.NAME(el, ctx) -> { redraw(), onSlide(), destroy() }.
   Pure logic lives in Widgets.c12alib so it can be tested with node (require this file). */
(function () {
  'use strict';
  const root = typeof window !== 'undefined' ? window : globalThis;
  const W = (root.Widgets = root.Widgets || {});

  /* ================= pure logic ================= */
  function mulberry32(a) {
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function normal(rnd) {               // Box-Muller
    let u = 0; while (u === 0) u = rnd();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rnd());
  }
  const SQ2PI = Math.sqrt(2 * Math.PI);
  const npdf = (x, m, s) => Math.exp(-0.5 * ((x - m) / s) ** 2) / (s * SQ2PI);
  function erf(x) {                    // Abramowitz-Stegun 7.1.26, |error| < 1.5e-7
    const s = Math.sign(x); x = Math.abs(x);
    const t = 1 / (1 + 0.3275911 * x);
    const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
    return s * y;
  }
  const Phi = z => 0.5 * (1 + erf(z / Math.SQRT2));

  // The 1-D data of c12fit: 60 % from N(-1.6, 0.55^2), 40 % from N(1.7, 0.75^2)
  const TRUE = [[0.6, -1.6, 0.55], [0.4, 1.7, 0.75]];
  function drawData(n, seed) {
    const r = mulberry32(seed), out = [];
    for (let i = 0; i < n; i++) {
      const c = r() < TRUE[0][0] ? TRUE[0] : TRUE[1];
      out.push(c[1] + c[2] * normal(r));
    }
    return out;
  }
  const mean = a => a.reduce((s, v) => s + v, 0) / a.length;
  // one Gaussian by maximum likelihood: the mean and the standard deviation with 1/n
  function fitGauss(d) {
    const m = mean(d), v = d.reduce((s, x) => s + (x - m) ** 2, 0) / d.length;
    return [[1, m, Math.sqrt(v)]];
  }
  // a K-component mixture by expectation-maximization, started from evenly spaced quantiles
  function fitMixture(d, K, iters) {
    const s = [...d].sort((a, b) => a - b), sd = fitGauss(d)[0][2];
    let comps = Array.from({ length: K }, (_, k) => [1 / K, s[Math.floor((k + 0.5) / K * s.length)], sd / K]);
    for (let it = 0; it < (iters || 200); it++) {
      const R = d.map(x => { const w = comps.map(([p, m, sg]) => p * npdf(x, m, sg)); const t = w.reduce((a, b) => a + b, 0) || 1e-300; return w.map(v => v / t); });
      comps = comps.map((_, k) => {
        const nk = R.reduce((a, r) => a + r[k], 0) || 1e-12;
        const m = R.reduce((a, r, i) => a + r[k] * d[i], 0) / nk;
        const v = R.reduce((a, r, i) => a + r[k] * (d[i] - m) ** 2, 0) / nk;
        return [nk / d.length, m, Math.sqrt(Math.max(v, 1e-4))];
      });
    }
    return comps;
  }
  const mixPdf = (comps, x) => comps.reduce((s, [p, m, sg]) => s + p * npdf(x, m, sg), 0);
  const kdePdf = (d, h, x) => d.reduce((s, xi) => s + npdf(x, xi, h), 0) / d.length;
  // average log-likelihood per point (natural log)
  const avgLL = (pdf, d) => d.reduce((s, x) => s + Math.log(Math.max(pdf(x), 1e-300)), 0) / d.length;
  function sampleMix(comps, n, seed) {
    const r = mulberry32(seed), out = [];
    for (let i = 0; i < n; i++) {
      let u = r(), k = 0;
      while (k < comps.length - 1 && u > comps[k][0]) { u -= comps[k][0]; k++; }
      out.push(comps[k][1] + comps[k][2] * normal(r));
    }
    return out;
  }
  function sampleKde(d, h, n, seed) {
    const r = mulberry32(seed), out = [];
    for (let i = 0; i < n; i++) out.push(d[Math.floor(r() * d.length)] + h * normal(r));
    return out;
  }
  const GAP = [-0.25, 0.35];     // the nearly empty stretch between the two clusters
  const gapShare = s => s.filter(x => x > GAP[0] && x < GAP[1]).length / s.length;

  // c12kl: target p = 0.5 N(-2, 0.6^2) + 0.5 N(2, 0.6^2); q = N(mu, sigma^2). KL on a grid of step 0.005.
  const KLX = []; for (let x = -10; x <= 10.0000001; x += 0.005) KLX.push(x);
  const pTarget = x => 0.5 * npdf(x, -2, 0.6) + 0.5 * npdf(x, 2, 0.6);
  function kl(mu, sg) {
    let f = 0, r = 0;
    for (const x of KLX) {
      const p = Math.max(pTarget(x), 1e-300), q = Math.max(npdf(x, mu, sg), 1e-300);
      f += p * Math.log(p / q); r += q * Math.log(q / p);
    }
    return { fwd: f * 0.005, rev: r * 0.005 };
  }
  const KL_BEST = { fwd: [0, 2.09], rev: [2, 0.6] };   // grid search (step 0.01), see section 12.1's Python

  // c12push: from z ~ N(0, I) to a shape
  function pushPoint(shape, z1, z2) {
    const u = Phi(z1);
    if (shape === 'ring') {
      const th = 2 * Math.PI * u, r = 2.2 + 0.16 * z2;
      return [r * Math.cos(th), r * Math.sin(th)];
    }
    if (shape === 'moons') {
      const n = 0.12 * z2;
      if (u < 0.5) { const th = Math.PI * u / 0.5; return [-0.55 + 1.35 * Math.cos(th) * (1 + n), -0.3 + 1.35 * Math.sin(th) * (1 + n)]; }
      const th = Math.PI * (u - 0.5) / 0.5; return [0.55 + 1.35 * Math.cos(th) * (1 + n) * -1, 0.3 - 1.35 * Math.sin(th) * (1 + n)];
    }
    const th = 0.4 + 3.4 * Math.PI * u, r = 0.3 + 2.5 * u + 0.12 * z2;   // spiral
    return [r * Math.cos(th), r * Math.sin(th)];
  }

  W.c12alib = { mulberry32, normal, npdf, Phi, drawData, fitGauss, fitMixture, mixPdf, kdePdf, avgLL, sampleMix, sampleKde, gapShare, GAP, kl, pTarget, KL_BEST, pushPoint };
  if (typeof document === 'undefined') return;

  /* ================= shared DOM helpers ================= */
  const G = () => root.GD;
  const css = n => G().css(n);
  const reduced = () => (G() && G().reducedMotion) ? G().reducedMotion() : false;
  const mk = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
  let uid = 0, seq = 0;
  function whenSeen(el, cb) {
    if (!('IntersectionObserver' in root)) { cb(); return { disconnect() {} }; }
    const io = new IntersectionObserver(es => { if (es.some(e => e.isIntersecting)) { io.disconnect(); cb(); } }, { threshold: 0.35 });
    io.observe(el);
    return io;
  }
  if (!document.getElementById('c12a-style')) {
    const st = document.createElement('style'); st.id = 'c12a-style';
    st.textContent = `
.c12a canvas { width: 100%; display: block; touch-action: auto; }
.c12a-hint { font: 500 .78em var(--ui); color: var(--ink-2); margin-left: auto; }
.c12a-seg { display: flex; flex-wrap: wrap; gap: .3em; }
.c12a-seg .btn { flex: 1 1 auto; }
.c12a-seg .btn[aria-pressed="true"] { background: var(--p-blue); border-color: var(--p-blue); color: #fff; }
.c12a-legend { display: flex; flex-wrap: wrap; gap: .3em 1em; font: 600 .76em var(--ui); color: var(--ink-2); margin-top: .35em; }
.c12a-legend i { display: inline-block; width: 1.1em; height: .7em; border-radius: 2px; vertical-align: -.05em; margin-right: .35em; }
.c12a-msg { font: 400 .8em/1.45 var(--ui); background: var(--sunk); border-radius: 6px; padding: .45em .6em; min-height: 4.4em; }
.c12a-msg b { color: var(--ink); }
.c12a .ctl.off { opacity: .45; }
`;
    document.head.appendChild(st);
  }
  function shell(el, key, title, hint) {
    el.textContent = '';
    el.classList.add('c12a');
    const n = ++uid, id = s => `c12a${key}${n}-${s}`;
    const head = mk('div', 'bench-h'), b = mk('b');
    b.textContent = el.dataset.title || title;
    head.append(b, mk('span', 'c12a-hint', hint || ''));
    const body = mk('div', 'bench-b'), vis = mk('div'), panel = mk('div', 'panel');
    body.append(vis, panel);
    el.append(head, body);
    return { id, vis, panel };
  }
  function canvas(label) {
    const cv = mk('canvas');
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
    r.append(lab, out); box.append(r, inp); ui.panel.append(box);
    return { inp, box, set(v) { inp.value = v; show(); }, get: () => +inp.value };
  }
  function segmented(ui, label, options, value, onChange) {
    const row = mk('div', 'btns c12a-seg');
    row.setAttribute('role', 'group'); row.setAttribute('aria-label', label);
    const bs = options.map(([v, text]) => {
      const b = mk('button', 'btn');
      b.type = 'button'; b.textContent = text; b.id = ui.id('s' + (++seq));
      b.setAttribute('aria-pressed', String(v === value));
      b.addEventListener('click', () => { bs.forEach(x => x.setAttribute('aria-pressed', String(x === b))); onChange(v); });
      row.append(b);
      return b;
    });
    ui.panel.append(row);
    return { row, set(v) { bs.forEach((b, i) => b.setAttribute('aria-pressed', String(options[i][0] === v))); } };
  }
  function buttons(ui, list) {
    const row = mk('div', 'btns');
    const out = list.map(([text, primary, fn]) => {
      const b = mk('button', 'btn' + (primary ? ' primary' : ''));
      b.type = 'button'; b.textContent = text; b.id = ui.id('b' + (++seq));
      b.addEventListener('click', fn); row.append(b);
      return b;
    });
    ui.panel.append(row);
    return out;
  }
  function metrics(ui, labels) {
    const box = mk('div', 'metrics');
    const out = labels.map(l => { const d = mk('div'), b = mk('b', null, '–'), s = mk('span', null, l); d.append(s, b); box.append(d); return b; });
    ui.panel.append(box);
    return out;
  }
  function legend(parent, items) {
    const lg = mk('div', 'c12a-legend');
    items.forEach(([tok, text, dashed]) => {
      const s = mk('span'), i = mk('i');
      i.style.background = dashed ? 'transparent' : `var(${tok})`;
      if (dashed) i.style.border = `2px solid var(${tok})`;
      s.append(i, document.createTextNode(text)); lg.append(s);
    });
    parent.append(lg);
  }
  // x axis with ticks along the bottom of a plot box
  function xAxis(c, X, y0, x0, x1, step, ink) {
    c.strokeStyle = ink; c.fillStyle = ink; c.lineWidth = 1;
    c.beginPath(); c.moveTo(X(x0), y0); c.lineTo(X(x1), y0); c.stroke();
    c.font = '11px ' + css('--ui'); c.textAlign = 'center';
    for (let v = Math.ceil(x0 / step) * step; v <= x1 + 1e-9; v += step) {
      c.beginPath(); c.moveTo(X(v), y0); c.lineTo(X(v), y0 + 4); c.stroke();
      c.fillText(String(Math.round(v * 10) / 10).replace('-', '−'), X(v), y0 + 15);
    }
  }
  const fmt = (v, d) => (v < 0 ? '−' : '') + Math.abs(v).toFixed(d);

  /* ================= c12fit ================= */
  W.c12fit = function (el) {
    const L = W.c12alib;
    const train = L.drawData(160, 7), test = L.drawData(160, 8);
    const ui = shell(el, 'fit', 'Fit a density, then sample', 'gray: data · blue: model · orange: samples');
    const cv = canvas('Histogram of 160 data points with two clusters, the fitted model density as a curve, and samples drawn from the model as dots and an outline histogram.');
    ui.vis.append(cv);
    legend(ui.vis, [['--line', 'training data'], ['--p-blue', 'model density'], ['--p-orange', 'samples from the model']]);
    let model = 'g1', logh = -0.6, seed = 101, samples = [], pdf = null, msgEl;
    const seg = segmented(ui, 'Model', [['g1', 'One Gaussian'], ['g2', 'Mixture of two'], ['kde', 'Kernel density']], model, v => { model = v; refit(); });
    const hs = slider(ui, 'h', 'kernel width h', { min: -2, max: 0.2, step: 0.02, value: logh, fmt: v => (10 ** v).toFixed(v < -1 ? 3 : 2) }, v => { logh = v; refit(); });
    buttons(ui, [['Draw new samples', true, () => { seed++; resample(); draw(); }]]);
    const m = metrics(ui, ['train log-lik', 'held-out log-lik', 'samples in the gap']);
    msgEl = mk('div', 'c12a-msg'); ui.panel.append(msgEl);
    let fitted = null;
    function refit() {
      hs.box.classList.toggle('off', model !== 'kde'); hs.inp.disabled = model !== 'kde';
      if (model === 'g1') fitted = L.fitGauss(train);
      else if (model === 'g2') fitted = L.fitMixture(train, 2, 200);
      const h = 10 ** logh;
      pdf = model === 'kde' ? x => L.kdePdf(train, h, x) : x => L.mixPdf(fitted, x);
      resample(); draw();
    }
    function resample() {
      samples = model === 'kde' ? L.sampleKde(train, 10 ** logh, 160, seed) : L.sampleMix(fitted, 160, seed);
    }
    function draw() {
      if (!cv.offsetParent && cv.width) return;
      const { ctx: c, w, h } = G().fit(cv, 1.9);
      c.clearRect(0, 0, w, h);
      const ink = css("--ink-2"), x0 = -4.5, x1 = 4.5, top = 10, base = h - 50, rug = h - 24;
      const X = v => 14 + (v - x0) / (x1 - x0) * (w - 28);
      const ymax = 0.62, Y = v => base - Math.min(v, ymax) / ymax * (base - top);
      const bw = 0.3, hist = d => { const b = {}; d.forEach(x => { const k = Math.floor(x / bw); b[k] = (b[k] || 0) + 1; }); return b; };
      // data histogram
      const hd = hist(train);
      c.fillStyle = css('--line');
      Object.keys(hd).forEach(k => { const a = k * bw, v = hd[k] / (train.length * bw); c.fillRect(X(a) + 1, Y(v), X(a + bw) - X(a) - 2, base - Y(v)); });
      // gap band
      c.fillStyle = css('--p-orange-soft'); c.globalAlpha = 0.55;
      c.fillRect(X(L.GAP[0]), top, X(L.GAP[1]) - X(L.GAP[0]), base - top); c.globalAlpha = 1;
      // samples: outline histogram and rug
      const hs2 = hist(samples);
      c.strokeStyle = css('--p-orange'); c.lineWidth = 2;
      Object.keys(hs2).forEach(k => { const a = k * bw, v = hs2[k] / (samples.length * bw); c.strokeRect(X(a) + 1, Y(v), X(a + bw) - X(a) - 2, base - Y(v)); });
      c.fillStyle = css('--p-orange');
      samples.forEach((x, i) => { if (x > x0 && x < x1) { c.beginPath(); c.arc(X(x), rug + (i % 3) * 4, 1.9, 0, 7); c.fill(); } });
      // model density
      c.strokeStyle = css('--p-blue'); c.lineWidth = 2.6; c.beginPath();
      for (let i = 0; i <= 300; i++) { const x = x0 + (x1 - x0) * i / 300, y = Y(pdf(x)); i ? c.lineTo(X(x), y) : c.moveTo(X(x), y); }
      c.stroke();
      xAxis(c, X, base, x0, x1, 1, ink);
      c.fillStyle = css('--p-orange'); c.font = '600 11px ' + css('--ui'); c.textAlign = 'center';
      c.fillText('gap', X((L.GAP[0] + L.GAP[1]) / 2), top + 10);
      // metrics
      const tr = L.avgLL(pdf, train), te = L.avgLL(pdf, test), gs = L.gapShare(samples);
      m[0].textContent = fmt(tr, 2); m[1].textContent = te < -99 ? '< −99' : fmt(te, 2); m[2].textContent = Math.round(gs * 100) + ' %';
      const hv = 10 ** logh;
      msgEl.innerHTML = model === 'g1' ? '<b>One bump for two clusters.</b> To cover both, the curve spreads over the gap, so many samples land where no data is.'
        : model === 'g2' ? '<b>Two bumps.</b> The mixture matches the shape: samples fall in the clusters and the held-out score is close to the best possible.'
        : hv < 0.06 ? '<b>Spikes on every point.</b> The training score soars but new data scores badly: samples are near-copies of training points.'
        : hv > 0.8 ? '<b>Too smooth.</b> Wide kernels blur the two clusters into one hill, like a single Gaussian.'
        : '<b>A smooth estimate.</b> Each point adds a small bump; with a good width this tracks the data closely.';
    }
    refit();
    return { redraw: draw, onSlide: draw, destroy() {} };
  };

  /* ================= c12kl ================= */
  W.c12kl = function (el) {
    const L = W.c12alib;
    const ui = shell(el, 'kl', 'Two ways to fit one Gaussian to two peaks', 'gray: target p · blue: model q');
    const cv = canvas('A target density with two peaks at minus 2 and plus 2, and one Gaussian q whose mean and width you set. The two KL divergences are shown on the right.');
    ui.vis.append(cv);
    legend(ui.vis, [['--line', 'target p (two peaks)'], ['--p-blue', 'model q = N(μ, σ²)']]);
    let mu = -0.8, sg = 1.2, anim = 0;
    const sm = slider(ui, 'mu', 'mean μ', { min: -4, max: 4, step: 0.01, value: mu, fmt: v => fmt(v, 2) }, v => { mu = v; draw(); });
    const ss = slider(ui, 'sg', 'width σ', { min: 0.2, max: 4, step: 0.01, value: sg, fmt: v => v.toFixed(2) }, v => { sg = v; draw(); });
    const go = (m2, s2) => {
      cancelAnimationFrame(anim);
      const m1 = mu, s1 = sg;
      if (reduced()) { mu = m2; sg = s2; sm.set(mu); ss.set(sg); draw(); return; }
      let t0 = 0;
      const f = ts => { if (!t0) t0 = ts; const u = Math.min(1, (ts - t0) / 900), e = u * u * (3 - 2 * u); mu = m1 + (m2 - m1) * e; sg = s1 + (s2 - s1) * e; sm.set(mu); ss.set(sg); draw(); if (u < 1) anim = requestAnimationFrame(f); };
      anim = requestAnimationFrame(f);
    };
    buttons(ui, [['Best KL(p‖q)', true, () => go(...L.KL_BEST.fwd)], ['Best KL(q‖p)', false, () => go(...L.KL_BEST.rev)]]);
    const m = metrics(ui, ['KL(p‖q) forward', 'KL(q‖p) reverse', 'q looks like']);
    const msgEl = mk('div', 'c12a-msg'); ui.panel.append(msgEl);
    function draw() {
      if (!cv.offsetParent && cv.width) return;
      const { ctx: c, w, h } = G().fit(cv, 2.0);
      c.clearRect(0, 0, w, h);
      const x0 = -5, x1 = 5, top = 10, base = h - 26, X = v => 14 + (v - x0) / (x1 - x0) * (w - 28);
      const ymax = 0.5, Y = v => base - Math.min(v, ymax) / ymax * (base - top);
      c.fillStyle = css('--line'); c.beginPath(); c.moveTo(X(x0), base);
      for (let i = 0; i <= 300; i++) { const x = x0 + (x1 - x0) * i / 300; c.lineTo(X(x), Y(L.pTarget(x))); }
      c.lineTo(X(x1), base); c.closePath(); c.fill();
      c.strokeStyle = css('--p-blue'); c.lineWidth = 2.8; c.beginPath();
      for (let i = 0; i <= 300; i++) { const x = x0 + (x1 - x0) * i / 300, y = Y(L.npdf(x, mu, sg)); i ? c.lineTo(X(x), y) : c.moveTo(X(x), y); }
      c.stroke();
      xAxis(c, X, base, x0, x1, 1, css('--ink-2'));
      const k = L.kl(mu, sg);
      m[0].textContent = k.fwd > 99 ? '> 99' : k.fwd.toFixed(3);
      m[1].textContent = k.rev > 99 ? '> 99' : k.rev.toFixed(3);
      const looks = Math.abs(Math.abs(mu) - 2) < 0.35 && sg < 0.9 ? 'one peak' : sg > 1.6 && Math.abs(mu) < 0.6 ? 'both, blurred' : '—';
      m[2].textContent = looks;
      msgEl.innerHTML = looks === 'one peak' ? '<b>Mode seeking.</b> Reverse KL is small: q puts its mass only where p is high. Forward KL is huge: p has a whole peak where q is almost zero.'
        : looks === 'both, blurred' ? '<b>Mode covering.</b> Forward KL (maximum likelihood) is small: q spreads over both peaks, but then puts mass in the empty middle.'
        : '<b>Move q</b> or press a button. Forward KL punishes missing any data; reverse KL punishes putting mass where there is no data.';
    }
    draw();
    return { redraw: draw, onSlide: draw, destroy() { cancelAnimationFrame(anim); } };
  };

  /* ================= c12push ================= */
  function hexRgb(s) {
    s = (s || '').trim();
    if (s.startsWith('#')) { if (s.length === 4) s = '#' + [...s.slice(1)].map(c => c + c).join(''); const n = parseInt(s.slice(1, 7), 16); return [n >> 16 & 255, n >> 8 & 255, n & 255]; }
    const m = s.match(/\d+(\.\d+)?/g); return m ? m.slice(0, 3).map(Number) : [128, 128, 128];
  }
  W.c12push = function (el) {
    const L = W.c12alib;
    const r = L.mulberry32(29), Z = [];
    for (let i = 0; i < 900; i++) Z.push([L.normal(r), L.normal(r)]);
    const ui = shell(el, 'push', 'From noise to data', 'color = where a point started');
    const cv = canvas('Points drawn from a two-dimensional Gaussian move, as t goes from 0 to 1, to the positions g(z) on a spiral, a ring or two moons. Each point keeps its color, so neighbors stay neighbors.');
    ui.vis.append(cv);
    let shape = 'spiral', t = 1, raf = 0, seen = null;
    const seg = segmented(ui, 'Target shape', [['spiral', 'Spiral'], ['ring', 'Ring'], ['moons', 'Two moons']], shape, v => { shape = v; play(); });
    const ts = slider(ui, 't', 'noise z → data g(z)', { min: 0, max: 1, step: 0.01, value: t, fmt: v => 't = ' + v.toFixed(2) }, v => { stop(); t = v; draw(); });
    buttons(ui, [['Play', true, () => play()]]);
    const msgEl = mk('div', 'c12a-msg'); ui.panel.append(msgEl);
    function stop() { cancelAnimationFrame(raf); raf = 0; }
    function play() {
      stop();
      if (reduced()) { t = 1; ts.set(t); draw(); return; }
      let t0 = 0;
      const f = now => {
        if (!cv.offsetParent) { t = 1; ts.set(t); stop(); return; }
        if (!t0) t0 = now;
        const u = Math.min(1, (now - t0) / 2200);
        t = u < 0.15 ? 0 : (u - 0.15) / 0.85; t = t * t * (3 - 2 * t); ts.set(t); draw();
        raf = u < 1 ? requestAnimationFrame(f) : 0;
      };
      raf = requestAnimationFrame(f);
    }
    function draw() {
      if (!cv.offsetParent && cv.width) return;
      const { ctx: c, w, h } = G().fit(cv, 1.75);
      c.clearRect(0, 0, w, h);
      const S = Math.min(w, h) / 7.9, cx = w / 2, cy = h / 2;
      c.strokeStyle = css('--line'); c.lineWidth = 1;
      c.beginPath(); c.moveTo(0, cy); c.lineTo(w, cy); c.moveTo(cx, 0); c.lineTo(cx, h); c.stroke();
      const stops = ['--p-blue', '--p-teal', '--p-green', '--p-gold', '--p-orange', '--p-rose'].map(k => hexRgb(css(k)));
      const col = u => { const p = Math.min(0.9999, Math.max(0, u)) * (stops.length - 1), i = Math.floor(p), f = p - i, a = stops[i], b = stops[i + 1]; return `rgb(${a.map((v, j) => Math.round(v + (b[j] - v) * f)).join(',')})`; };
      for (const [z1, z2] of Z) {
        const g = L.pushPoint(shape, z1, z2), x = (1 - t) * z1 + t * g[0], y = (1 - t) * z2 + t * g[1];
        c.fillStyle = col(L.Phi(z1)); c.beginPath(); c.arc(cx + x * S, cy - y * S, 2.1, 0, 7); c.fill();
      }
      c.fillStyle = css('--ink'); c.font = '600 13px ' + css('--ui'); c.textAlign = 'left';
      c.fillText(t < 0.02 ? 'z ~ N(0, I): pure noise' : t > 0.98 ? 'x = g(z): looks like data' : 'moving: (1 − t)·z + t·g(z)', 10, 18);
      msgEl.innerHTML = t > 0.98
        ? '<b>The generator is just a function.</b> Feed it fresh noise and it returns a fresh point on the shape. Neighbors in z stay neighbors in x (same color, side by side).'
        : '<b>Every point starts as noise.</b> The color is fixed by where it starts, so you can follow where g sends it.';
    }
    draw();
    seen = whenSeen(el, () => { if (!reduced()) play(); });
    return { redraw: draw, onSlide: draw, destroy() { stop(); seen && seen.disconnect(); } };
  };
})();
