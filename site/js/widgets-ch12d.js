/* Chapter 12, section 12.4 (diffusion models).
     Widgets.c12diff   2-D diffusion on a mixture of Gaussians (a ring of 8 clusters or a spiral). The t slider
                       noises the data with the closed-form jump; "Generate" runs the reverse (DDPM) process from
                       pure noise. The noise predictor is exact (the noised data is again a Gaussian mixture, so its
                       score is known in closed form): no training, only the sampling algorithm.
     Widgets.c12lang   Langevin dynamics on a 1-D two-peak density: plain Langevin, no noise (gradient ascent) or
                       annealed Langevin (a falling sequence of noise levels), from spread-out or one-sided starts.
     Widgets.c12sched  the noise schedule: alpha-bar_t for the linear and the cosine schedule, and an 8 x 8 digit
                       noised to step t under each.
   Contract: Widgets.NAME(el, ctx) -> { redraw(), onSlide(), destroy() }.
   Pure logic lives in Widgets.c12dlib so it can be tested with node (require this file). */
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
  function normal(rnd) {
    let u = 0; while (u === 0) u = rnd();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rnd());
  }
  // Schedules with T = 1000. LIN[t] and COS[t] are alpha-bar_t, with alpha-bar_0 = 1.
  const T = 1000;
  const LIN = [1], COS = [1];
  (function () {
    let a = 1;
    for (let t = 1; t <= T; t++) { const b = 1e-4 + (0.02 - 1e-4) * (t - 1) / (T - 1); a *= 1 - b; LIN.push(a); }
    const s = 0.008, fc = t => Math.cos((t / T + s) / (1 + s) * Math.PI / 2) ** 2;
    a = 1;
    for (let t = 1; t <= T; t++) { const b = Math.min(1 - fc(t) / fc(t - 1), 0.999); a *= 1 - b; COS.push(a); }
  })();

  // 2-D data: mixtures of equal-weight isotropic Gaussians
  function ringMix() {
    const M = [];
    for (let k = 0; k < 8; k++) { const th = 2 * Math.PI * k / 8; M.push([1.6 * Math.cos(th), 1.6 * Math.sin(th)]); }
    return { M, s: 0.12 };
  }
  function spiralMix() {
    const M = [];
    for (let k = 0; k < 22; k++) { const u = k / 21, th = 0.6 + 3.1 * Math.PI * u, r = 0.25 + 1.65 * u; M.push([r * Math.cos(th), r * Math.sin(th)]); }
    return { M, s: 0.07 };
  }
  const MIX = { ring: ringMix(), spiral: spiralMix() };
  function sampleMix2(mix, n, seed) {
    const r = mulberry32(seed), out = [];
    for (let i = 0; i < n; i++) { const m = mix.M[Math.floor(r() * mix.M.length)]; out.push([m[0] + mix.s * normal(r), m[1] + mix.s * normal(r)]); }
    return out;
  }
  // density and score of the noised mixture: components N(sqrt(ab) m_k, (ab s^2 + 1 - ab) I)
  function density2(mix, ab, x, y) {
    const v = ab * mix.s * mix.s + 1 - ab, q = Math.sqrt(ab), K = mix.M.length;
    let p = 0;
    for (const m of mix.M) { const dx = x - q * m[0], dy = y - q * m[1]; p += Math.exp(-0.5 * (dx * dx + dy * dy) / v); }
    return p / (K * 2 * Math.PI * v);
  }
  function score2(mix, ab, x, y) {
    const v = ab * mix.s * mix.s + 1 - ab, q = Math.sqrt(ab);
    let mx = -Infinity;
    const L = mix.M.map(m => { const dx = x - q * m[0], dy = y - q * m[1], l = -0.5 * (dx * dx + dy * dy) / v; if (l > mx) mx = l; return [l, dx, dy]; });
    let z = 0, sx = 0, sy = 0;
    for (const [l, dx, dy] of L) { const r = Math.exp(l - mx); z += r; sx += r * dx; sy += r * dy; }
    return [-sx / z / v, -sy / z / v];
  }
  // one ancestral (DDPM) step from step t to an earlier step tp, with the exact noise prediction
  function ddpmStep(mix, sched, pts, t, tp, rnd) {
    const a = sched[t], ap = sched[tp], b = 1 - a / ap, sq = Math.sqrt(1 - a);
    const sd = tp > 0 ? Math.sqrt(b * (1 - ap) / (1 - a)) : 0;
    for (const p of pts) {
      const s = score2(mix, a, p[0], p[1]);
      const ex = -sq * s[0], ey = -sq * s[1];             // predicted noise eps-hat = -sqrt(1 - abar) * score
      p[0] = (p[0] - b / sq * ex) / Math.sqrt(1 - b) + sd * normal(rnd);
      p[1] = (p[1] - b / sq * ey) / Math.sqrt(1 - b) + sd * normal(rnd);
    }
  }
  const TAU = []; for (let i = 0; i <= 100; i++) TAU.push(Math.round(i * T / 100));   // 100 reverse steps

  // 1-D Langevin target: 0.3 N(-2, 0.5^2) + 0.7 N(2, 0.5^2); smoothed by extra noise of variance s2
  const LW = [0.3, 0.7], LM = [-2, 2], LV = 0.25;
  function pdf1(x, s2) {
    const v = LV + (s2 || 0);
    return LW.reduce((p, w, k) => p + w * Math.exp(-0.5 * (x - LM[k]) ** 2 / v) / Math.sqrt(2 * Math.PI * v), 0);
  }
  function score1(x, s2) {
    const v = LV + (s2 || 0);
    const l = LW.map((w, k) => Math.log(w) - 0.5 * (x - LM[k]) ** 2 / v), mx = Math.max(...l);
    const r = l.map(a => Math.exp(a - mx)), z = r[0] + r[1];
    return -(r[0] * (x - LM[0]) + r[1] * (x - LM[1])) / z / v;
  }
  // annealed Langevin: 10 noise levels from 2.5 down to 0.05 (geometric)
  const SIGMAS = []; for (let i = 0; i < 10; i++) SIGMAS.push(2.5 * Math.pow(0.05 / 2.5, i / 9));
  function langStep(xs, method, eta, step, total, rnd) {
    let s2 = 0, e = eta;
    if (method === 'anneal') {
      const lev = Math.min(SIGMAS.length - 1, Math.floor(step / (total / SIGMAS.length)));
      s2 = SIGMAS[lev] ** 2; e = eta * (LV + s2) / (LV + SIGMAS[SIGMAS.length - 1] ** 2);
    }
    for (let i = 0; i < xs.length; i++) {
      xs[i] += e * score1(xs[i], s2) + (method === 'grad' ? 0 : Math.sqrt(2 * e) * normal(rnd));
    }
    return s2;
  }
  W.c12dlib = { mulberry32, normal, T, LIN, COS, MIX, sampleMix2, density2, score2, ddpmStep, TAU, pdf1, score1, SIGMAS, langStep };
  if (typeof document === 'undefined') return;

  /* ================= shared DOM helpers ================= */
  const G = () => root.GD;
  const css = n => G().css(n);
  const reduced = () => (G() && G().reducedMotion) ? G().reducedMotion() : false;
  const mk = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
  let uid = 0, seq = 0;
  if (!document.getElementById('c12d-style')) {
    const st = document.createElement('style'); st.id = 'c12d-style';
    st.textContent = `
.c12d canvas { width: 100%; display: block; touch-action: auto; }
.c12d-hint { font: 500 .78em var(--ui); color: var(--ink-2); margin-left: auto; }
.c12d-seg { display: flex; flex-wrap: wrap; gap: .3em; }
.c12d-seg .btn { flex: 1 1 auto; }
.c12d-seg .btn[aria-pressed="true"] { background: var(--p-blue); border-color: var(--p-blue); color: #fff; }
.c12d-legend { display: flex; flex-wrap: wrap; gap: .3em 1em; font: 600 .76em var(--ui); color: var(--ink-2); margin-top: .35em; }
.c12d-legend i { display: inline-block; width: 1.1em; height: .7em; border-radius: 2px; vertical-align: -.05em; margin-right: .35em; }
.c12d-msg { font: 400 .8em/1.45 var(--ui); background: var(--sunk); border-radius: 6px; padding: .45em .6em; min-height: 5.8em; }
.c12d-msg b { color: var(--ink); }
`;
    document.head.appendChild(st);
  }
  function shell(el, key, title, hint) {
    el.textContent = '';
    el.classList.add('c12d');
    const n = ++uid, id = s => `c12d${key}${n}-${s}`;
    const head = mk('div', 'bench-h'), b = mk('b');
    b.textContent = el.dataset.title || title;
    head.append(b, mk('span', 'c12d-hint', hint || ''));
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
    const row = mk('div', 'btns c12d-seg');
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
  function check(ui, key, label, value, onChange) {
    const lab = mk('label', 'chk'), inp = mk('input');
    inp.type = 'checkbox'; inp.id = ui.id(key); inp.checked = value;
    inp.addEventListener('change', () => onChange(inp.checked));
    lab.append(inp, document.createTextNode(' ' + label));
    ui.panel.append(lab);
    return inp;
  }
  function legend(parent, items) {
    const lg = mk('div', 'c12d-legend');
    items.forEach(([tok, text]) => {
      const s = mk('span'), i = mk('i');
      i.style.background = `var(${tok})`;
      s.append(i, document.createTextNode(text)); lg.append(s);
    });
    parent.append(lg);
  }
  function hexRgb(s) {
    s = (s || '').trim();
    if (s.startsWith('#')) { if (s.length === 4) s = '#' + [...s.slice(1)].map(c => c + c).join(''); const n = parseInt(s.slice(1, 7), 16); return [n >> 16 & 255, n >> 8 & 255, n & 255]; }
    const m = s.match(/\d+(\.\d+)?/g); return m ? m.slice(0, 3).map(Number) : [128, 128, 128];
  }
  const SUP = '⁰¹²³⁴⁵⁶⁷⁸⁹';
  const fmtAb = v => v >= 0.01 ? v.toFixed(3) : v >= 1e-9 ? (() => { const e = Math.floor(Math.log10(v)), m = v / 10 ** e; return m.toFixed(1) + ' × 10⁻' + String(-e).split('').map(d => SUP[+d]).join(''); })() : '≈ 0';
  function arrowTo(c, x1, y1, x2, y2, head) {
    const dx = x2 - x1, dy = y2 - y1, L = Math.hypot(dx, dy);
    if (L < 1.5) { c.beginPath(); c.arc(x1, y1, 1.2, 0, 7); c.fill(); return; }
    const ux = dx / L, uy = dy / L, h = Math.min(head, L * 0.6);
    c.beginPath(); c.moveTo(x1, y1); c.lineTo(x2 - ux * h * 0.6, y2 - uy * h * 0.6); c.stroke();
    c.beginPath(); c.moveTo(x2, y2); c.lineTo(x2 - ux * h - uy * h * 0.45, y2 - uy * h + ux * h * 0.45); c.lineTo(x2 - ux * h + uy * h * 0.45, y2 - uy * h - ux * h * 0.45); c.closePath(); c.fill();
  }

  /* ================= c12diff ================= */
  W.c12diff = function (el) {
    const L = W.c12dlib, N = 500;
    const ui = shell(el, 'diff', 'Diffusion in two dimensions', 'orange: data being noised · blue: generated');
    const cv = canvas('A cloud of points in the plane. At t = 0 they form the data (eight clusters on a ring, or a spiral). Moving t up blurs them into a round cloud of pure noise. Generate starts from pure noise and runs the reverse process, which carries the points back onto the data. The shaded background is the density of the noised data at step t; optional arrows show the direction the denoiser pushes each point.');
    ui.vis.append(cv);
    legend(ui.vis, [['--p-orange', 'forward: data + noise'], ['--p-blue', 'reverse: generated'], ['--p-teal', 'denoising direction']]);
    let key = 'ring', mix = L.MIX[key], mode = 'fwd', t = 0, arrows = false, raf = 0, genSeed = 1;
    let X0 = [], EPS = [], GEN = [];
    function setData() {
      mix = L.MIX[key];
      X0 = L.sampleMix2(mix, N, 21);
      const r = L.mulberry32(22); EPS = X0.map(() => [L.normal(r), L.normal(r)]);
    }
    setData();
    segmented(ui, 'Data', [['ring', 'Ring of 8'], ['spiral', 'Spiral']], key, v => { stop(); key = v; setData(); mode = 'fwd'; t = 0; ts.set(0); draw(); });
    const ts = slider(ui, 't', 'diffusion step t', { min: 0, max: 1000, step: 1, value: 0, fmt: v => 't = ' + v }, v => { stop(); mode = 'fwd'; t = v; draw(); });
    buttons(ui, [['Add noise', false, () => playFwd()], ['Generate from noise', true, () => generate()]]);
    check(ui, 'arr', 'Show denoising arrows', arrows, v => { arrows = v; draw(); });
    const m = metrics(ui, ['step t', 'signal √ᾱₜ', 'noise √(1−ᾱₜ)']);
    const msgEl = mk('div', 'c12d-msg'); ui.panel.append(msgEl);
    function stop() { cancelAnimationFrame(raf); raf = 0; }
    function playFwd() {
      stop(); mode = 'fwd';
      if (reduced()) { t = 1000; ts.set(t); draw(); return; }
      let t0 = 0;
      const f = now => {
        if (!cv.offsetParent) { t = 1000; ts.set(t); stop(); return; }
        if (!t0) t0 = now;
        const u = Math.min(1, (now - t0) / 2600);
        t = Math.round(1000 * u); ts.set(t); draw();
        raf = u < 1 ? requestAnimationFrame(f) : 0;
      };
      raf = requestAnimationFrame(f);
    }
    function generate() {
      stop(); mode = 'gen';
      const r = L.mulberry32(100 + (genSeed++));
      GEN = []; for (let i = 0; i < N; i++) GEN.push([L.normal(r), L.normal(r)]);
      let i = L.TAU.length - 1; t = 1000; ts.set(t);
      const stepTo = k => { while (i > k) { L.ddpmStep(mix, L.LIN, GEN, L.TAU[i], L.TAU[i - 1], r); i--; } t = L.TAU[i]; ts.set(t); };
      if (reduced()) { stepTo(0); draw(); return; }
      let t0 = 0;
      const f = now => {
        if (!cv.offsetParent) { stepTo(0); draw(); stop(); return; }
        if (!t0) t0 = now;
        const u = Math.min(1, (now - t0) / 3600);
        stepTo(Math.round((L.TAU.length - 1) * (1 - u))); draw();
        raf = u < 1 ? requestAnimationFrame(f) : 0;
      };
      draw();
      raf = requestAnimationFrame(f);
    }
    const heat = document.createElement('canvas'); heat.width = 66; heat.height = 50;
    function draw() {
      if (!cv.offsetParent && cv.width) return;
      const { ctx: c, w, h } = G().fit(cv, 1.8);
      c.clearRect(0, 0, w, h);
      const yr = 3.0, xr = yr * w / h, S = h / (2 * yr), cx = w / 2, cy = h / 2;
      const P = (x, y) => [cx + x * S, cy - y * S];
      const ab = L.LIN[t];
      // background: density of the noised data at step t
      const hc = heat.getContext('2d'), img = hc.createImageData(heat.width, heat.height), rgb = hexRgb(css('--p-blue'));
      const D = new Float64Array(heat.width * heat.height); let mx = 0;
      for (let j = 0; j < heat.height; j++) for (let i = 0; i < heat.width; i++) {
        const x = -xr + (i + 0.5) / heat.width * 2 * xr, y = yr - (j + 0.5) / heat.height * 2 * yr;
        const d = L.density2(mix, ab, x, y); D[j * heat.width + i] = d; if (d > mx) mx = d;
      }
      for (let k = 0; k < D.length; k++) { const a = Math.pow(D[k] / mx, 0.6); img.data[4 * k] = rgb[0]; img.data[4 * k + 1] = rgb[1]; img.data[4 * k + 2] = rgb[2]; img.data[4 * k + 3] = Math.round(a * 70); }
      hc.putImageData(img, 0, 0);
      c.imageSmoothingEnabled = true; c.drawImage(heat, 0, 0, w, h);
      c.strokeStyle = css('--line'); c.lineWidth = 1;
      c.beginPath(); c.moveTo(0, cy); c.lineTo(w, cy); c.moveTo(cx, 0); c.lineTo(cx, h); c.stroke();
      // points
      const q = Math.sqrt(ab), n = Math.sqrt(1 - ab);
      const pts = mode === 'gen' ? GEN : X0.map((p, k) => [q * p[0] + n * EPS[k][0], q * p[1] + n * EPS[k][1]]);
      c.fillStyle = css(mode === 'gen' ? '--p-blue' : '--p-orange');
      for (const [x, y] of pts) { const [px, py] = P(x, y); if (px > -3 && px < w + 3 && py > -3 && py < h + 3) { c.beginPath(); c.arc(px, py, 2, 0, 7); c.fill(); } }
      // denoising arrows: minus the predicted noise, i.e. sqrt(1 - abar) times the score
      if (arrows && t > 0) {
        c.strokeStyle = c.fillStyle = css('--p-teal'); c.lineWidth = 1.5;
        for (let gx = -3; gx <= 3.001; gx += 0.5) for (let gy = -2.25; gy <= 2.251; gy += 0.5) {
          const s = L.score2(mix, ab, gx, gy), vx = n * s[0], vy = n * s[1], len = Math.hypot(vx, vy);
          const k = Math.min(0.38, 0.16 * len) / (len || 1);
          const [a1, b1] = P(gx, gy), [a2, b2] = P(gx + vx * k, gy + vy * k);
          arrowTo(c, a1, b1, a2, b2, 6);
        }
      }
      c.fillStyle = css('--ink'); c.font = '600 13px ' + css('--ui'); c.textAlign = 'left';
      c.fillText(mode === 'gen' ? (t > 0 ? 'reverse process: denoising…' : 'generated samples (t = 0)') : (t === 0 ? 'the data (t = 0)' : t >= 990 ? 'pure noise' : 'data + noise'), 10, 18);
      m[0].textContent = String(t); m[1].textContent = q.toFixed(3); m[2].textContent = n.toFixed(3);
      msgEl.innerHTML = mode === 'gen'
        ? (t > 0 ? '<b>Running the reverse process.</b> Each step removes the noise the denoiser predicts, then adds back a little fresh noise. The clusters appear only near the end.'
          : '<b>New samples.</b> Every point started as pure noise. They land on all the clusters in about equal numbers: diffusion covers every mode. Press Generate again for a fresh set.')
        : t === 0 ? '<b>The data.</b> Drag t to add noise with the closed-form jump, or press Add noise. Then press Generate to run the process backward.'
        : t < 300 ? '<b>Blurring.</b> The clusters widen and shrink toward the center: the signal is multiplied by √ᾱₜ and noise of size √(1 − ᾱₜ) is added.'
        : t < 700 ? '<b>The shape is going.</b> The density in the background is almost one round blob; turn on the arrows to see where the denoiser would push each point.'
        : '<b>Pure noise.</b> Almost nothing of the data is left (√ᾱₜ is tiny). This is where generation starts: a standard Gaussian cloud.';
    }
    draw();
    return { redraw: draw, onSlide: draw, destroy() { stop(); } };
  };

  /* ================= c12lang ================= */
  W.c12lang = function (el) {
    const L = W.c12dlib, N = 400, TOTAL = 600;
    const ui = shell(el, 'lang', 'Langevin dynamics: sample by following the score', 'gray: target p · blue: particles');
    const cv = canvas('A target density with a small peak at minus 2 (30 percent of the mass) and a large peak at plus 2 (70 percent). Four hundred particles move by following the score plus random noise; their histogram is drawn over the target.');
    ui.vis.append(cv);
    legend(ui.vis, [['--line', 'target p (30 % / 70 %)'], ['--p-blue', 'particles'], ['--p-teal', 'blurred target (annealing)']]);
    let method = 'lang', start = 'spread', logEta = -1.6, xs = [], step = 0, s2 = 0, raf = 0, seed = 3;
    function reset() {
      stop(); step = 0; s2 = 0;
      const r = L.mulberry32(seed);
      xs = []; for (let i = 0; i < N; i++) xs.push(start === 'spread' ? -5 + 10 * r() : -2 + 0.3 * L.normal(r));
      draw();
    }
    segmented(ui, 'Method', [['lang', 'Langevin'], ['grad', 'No noise'], ['anneal', 'Annealed']], method, v => { method = v; reset(); });
    segmented(ui, 'Start', [['spread', 'Start spread out'], ['left', 'Start on the left']], start, v => { start = v; reset(); });
    slider(ui, 'eta', 'step size η', { min: -3, max: -0.8, step: 0.05, value: logEta, fmt: v => (10 ** v).toFixed(v < -2 ? 4 : 3) }, v => { logEta = v; reset(); });
    buttons(ui, [['Run 600 steps', true, () => run()], ['Reset', false, () => { seed++; reset(); }]]);
    const m = metrics(ui, ['steps', 'right peak (true 70 %)', 'right-peak width (true 0.50)']);
    const msgEl = mk('div', 'c12d-msg'); ui.panel.append(msgEl);
    function stop() { cancelAnimationFrame(raf); raf = 0; }
    function advance(k) {
      const r = L.mulberry32(1000 + seed * 7919 + step);
      for (let i = 0; i < k && step < TOTAL; i++) { s2 = L.langStep(xs, method, 10 ** logEta, step, TOTAL, r); step++; }
    }
    function run() {
      if (step >= TOTAL) reset();
      stop();
      if (reduced()) { advance(TOTAL); draw(); return; }
      const f = () => {
        if (!cv.offsetParent) { advance(TOTAL); draw(); stop(); return; }
        advance(8); draw();
        raf = step < TOTAL ? requestAnimationFrame(f) : 0;
      };
      raf = requestAnimationFrame(f);
    }
    function draw() {
      if (!cv.offsetParent && cv.width) return;
      const { ctx: c, w, h } = G().fit(cv, 1.9);
      c.clearRect(0, 0, w, h);
      const x0 = -5, x1 = 5, top = 12, base = h - 46, rug = h - 20;
      const X = v => 14 + (v - x0) / (x1 - x0) * (w - 28);
      const ymax = 0.75, Y = v => base - Math.min(v, ymax) / ymax * (base - top);
      c.fillStyle = css('--line'); c.beginPath(); c.moveTo(X(x0), base);
      for (let i = 0; i <= 300; i++) { const x = x0 + (x1 - x0) * i / 300; c.lineTo(X(x), Y(L.pdf1(x, 0))); }
      c.lineTo(X(x1), base); c.closePath(); c.fill();
      if (method === 'anneal' && step > 0 && step < TOTAL) {
        c.strokeStyle = css('--p-teal'); c.lineWidth = 2; c.setLineDash([5, 4]); c.beginPath();
        for (let i = 0; i <= 300; i++) { const x = x0 + (x1 - x0) * i / 300, y = Y(L.pdf1(x, s2)); i ? c.lineTo(X(x), y) : c.moveTo(X(x), y); }
        c.stroke(); c.setLineDash([]);
      }
      const bw = 0.25, hist = {};
      xs.forEach(x => { if (x > x0 && x < x1) { const k = Math.floor(x / bw); hist[k] = (hist[k] || 0) + 1; } });
      c.strokeStyle = css('--p-blue'); c.lineWidth = 2;
      Object.keys(hist).forEach(k => { const a = k * bw, v = hist[k] / (xs.length * bw); c.strokeRect(X(a) + 1, Y(v), X(a + bw) - X(a) - 2, base - Y(v)); });
      c.fillStyle = css('--p-blue');
      xs.forEach((x, i) => { if (x > x0 && x < x1) { c.beginPath(); c.arc(X(x), rug + (i % 4) * 3 - 4, 1.7, 0, 7); c.fill(); } });
      c.strokeStyle = c.fillStyle = css('--ink-2'); c.lineWidth = 1;
      c.beginPath(); c.moveTo(X(x0), base); c.lineTo(X(x1), base); c.stroke();
      c.font = '11px ' + css('--ui'); c.textAlign = 'center';
      for (let v = -4; v <= 4; v += 2) { c.fillText(String(v).replace('-', '−'), X(v), base + 13); }
      const right = xs.filter(x => x > 0), share = right.length / xs.length;
      const mu = right.reduce((a, b) => a + b, 0) / (right.length || 1);
      const sd = Math.sqrt(right.reduce((a, b) => a + (b - mu) ** 2, 0) / (right.length || 1));
      m[0].textContent = String(step); m[1].textContent = Math.round(share * 100) + ' %'; m[2].textContent = right.length ? sd.toFixed(2) : '–';
      const done = step >= TOTAL;
      msgEl.innerHTML = !step ? '<b>Press Run.</b> Each step moves every particle a little uphill along the score, ' + (method === 'grad' ? 'with no random kick.' : 'plus a small random kick.')
        : !done ? '<b>Running…</b>' + (method === 'anneal' ? ' The target is first blurred (dashed), so particles can move between the peaks; the blur shrinks level by level.' : '')
        : method === 'grad' ? '<b>No noise: gradient ascent.</b> Every particle climbs to the nearest peak and stops there. You get the peaks, not samples: the width collapses toward zero.'
        : method === 'anneal' ? '<b>Annealed Langevin.</b> Heavy blur first lets particles find both peaks in the right proportions; then the blur is removed level by level. This is the idea behind score-based diffusion.'
        : (Math.abs(share - 0.7) > 0.1 ? '<b>Right shapes, wrong shares.</b> Inside each peak the particles look like samples, but almost none cross the empty gap, so the 30/70 split is wrong. Try Annealed.'
          : '<b>Samples.</b> With the random kick, particles spread over each peak with the right width and the right shares.');
    }
    reset();
    return { redraw: draw, onSlide: draw, destroy() { stop(); } };
  };

  /* ================= c12sched ================= */
  W.c12sched = function (el) {
    const L = W.c12dlib;
    const ui = shell(el, 'sched', 'The noise schedule', 'blue: linear · orange: cosine');
    const cv = canvas('A plot of alpha-bar t, the share of the signal variance left at step t, for the linear schedule (blue, falls fast) and the cosine schedule (orange, falls slowly and evenly). Below: a clean handwritten digit and the same digit noised to step t under each schedule.');
    ui.vis.append(cv);
    let t = 250, idx = 0, raf = 0;
    const data = () => root.C12DIGITS && root.C12DIGITS.test;
    function eps(k) { const r = L.mulberry32(500 + k), e = []; for (let i = 0; i < 64; i++) e.push(L.normal(r)); return e; }
    let E = eps(0);
    const ts = slider(ui, 't', 'diffusion step t', { min: 0, max: 1000, step: 1, value: t, fmt: v => 't = ' + v }, v => { stop(); t = v; draw(); });
    buttons(ui, [['Play 0 → 1000', true, () => play()], ['Another digit', false, () => { const n = data() ? data().length : 1; idx = (idx + 1) % n; E = eps(idx); draw(); }]]);
    const m = metrics(ui, ['linear ᾱₜ', 'cosine ᾱₜ', 'step t']);
    const msgEl = mk('div', 'c12d-msg'); ui.panel.append(msgEl);
    function stop() { cancelAnimationFrame(raf); raf = 0; }
    function play() {
      stop();
      if (reduced()) { t = 1000; ts.set(t); draw(); return; }
      let t0 = 0;
      const f = now => {
        if (!cv.offsetParent) { stop(); return; }
        if (!t0) t0 = now;
        const u = Math.min(1, (now - t0) / 3000);
        t = Math.round(1000 * u); ts.set(t); draw();
        raf = u < 1 ? requestAnimationFrame(f) : 0;
      };
      raf = requestAnimationFrame(f);
    }
    function img() {
      const d = data();
      if (d) return d[idx].map(v => 2 * v - 1);
      const a = []; for (let i = 0; i < 64; i++) { const r = i >> 3, c = i & 7; a.push((r === 1 || r === 6 || c === 2 || c === 5) && r > 0 && r < 7 && c > 1 && c < 6 ? 1 : -1); }
      return a;
    }
    function drawImg(c, x, y, s, px) {
      c.fillStyle = css('--surface'); c.fillRect(x, y, 8 * s, 8 * s);
      const ink = hexRgb(css('--ink'));
      for (let i = 0; i < 64; i++) {
        const v = Math.max(0, Math.min(1, (px[i] + 1) / 2));
        c.fillStyle = `rgba(${ink[0]},${ink[1]},${ink[2]},${v.toFixed(3)})`;
        c.fillRect(x + (i & 7) * s, y + (i >> 3) * s, s + 0.3, s + 0.3);
      }
      c.strokeStyle = css('--line'); c.lineWidth = 1; c.strokeRect(x - 0.5, y - 0.5, 8 * s + 1, 8 * s + 1);
    }
    function draw() {
      if (!cv.offsetParent && cv.width) return;
      const { ctx: c, w, h } = G().fit(cv, 1.55);
      c.clearRect(0, 0, w, h);
      const ph = h * 0.5, left = 34, right = w - 12, top = 10, base = ph;
      const X = v => left + v / 1000 * (right - left), Y = v => base - v * (base - top);
      c.strokeStyle = c.fillStyle = css('--ink-2'); c.lineWidth = 1;
      c.beginPath(); c.moveTo(left, top); c.lineTo(left, base); c.lineTo(right, base); c.stroke();
      c.font = '11px ' + css('--ui'); c.textAlign = 'right';
      [0, 0.5, 1].forEach(v => c.fillText(String(v), left - 5, Y(v) + 4));
      c.textAlign = 'center';
      [0, 250, 500, 750, 1000].forEach(v => c.fillText(String(v), X(v), base + 13));
      c.textAlign = 'right'; c.fillText('ᾱₜ: share of the signal left', right, top + 10);
      [['--p-blue', L.LIN], ['--p-orange', L.COS]].forEach(([tok, A]) => {
        c.strokeStyle = css(tok); c.lineWidth = 2.6; c.beginPath();
        for (let s = 0; s <= 1000; s += 5) { s ? c.lineTo(X(s), Y(A[s])) : c.moveTo(X(s), Y(A[s])); }
        c.stroke();
      });
      c.strokeStyle = css('--ink'); c.lineWidth = 1; c.setLineDash([4, 3]);
      c.beginPath(); c.moveTo(X(t), top); c.lineTo(X(t), base); c.stroke(); c.setLineDash([]);
      [['--p-blue', L.LIN], ['--p-orange', L.COS]].forEach(([tok, A]) => { c.fillStyle = css(tok); c.beginPath(); c.arc(X(t), Y(A[t]), 4.5, 0, 7); c.fill(); });
      // thumbnails
      const x0 = img(), s = Math.min((h - ph - 44) / 8, (w - 40) / 30), gy = ph + 34;
      const noisy = A => x0.map((v, i) => Math.sqrt(A[t]) * v + Math.sqrt(1 - A[t]) * E[i]);
      const cols = [['clean x₀', x0, '--ink-2'], ['linear, step t', noisy(L.LIN), '--p-blue'], ['cosine, step t', noisy(L.COS), '--p-orange']];
      const gap = (w - 3 * 8 * s) / 4;
      cols.forEach(([lab, px, tok], k) => {
        const x = gap + k * (8 * s + gap);
        drawImg(c, x, gy, s, px);
        c.fillStyle = css(tok); c.font = '600 12px ' + css('--ui'); c.textAlign = 'center';
        c.fillText(lab, x + 4 * s, gy - 7);
      });
      m[0].textContent = fmtAb(L.LIN[t]); m[1].textContent = fmtAb(L.COS[t]); m[2].textContent = String(t);
      msgEl.innerHTML = t === 0 ? '<b>No noise yet.</b> ᾱ₀ = 1: all of the signal is there. Drag t or press Play.'
        : t < 200 ? '<b>Early steps.</b> Both schedules add only a little noise; the digit is easy to read.'
        : t < 600 ? '<b>The linear schedule races ahead.</b> Its ᾱₜ falls fast, so the digit is mostly gone by the middle. The cosine schedule removes the signal more evenly.'
        : t < 950 ? '<b>Late steps.</b> Under the linear schedule these steps are almost all noise already, so they teach the network little. Cosine keeps them useful.'
        : '<b>The end of the chain.</b> Both reach (almost) pure noise, which is where sampling starts.';
    }
    draw();
    return { redraw: draw, onSlide: draw, destroy() { stop(); } };
  };
})();
