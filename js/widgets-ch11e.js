/* Chapter 11, section 11.5 (guidance, latent diffusion and text-to-image).
     Widgets.c11guide     classifier-free guidance on a toy: three classes in the plane, exact noise predictions,
                          a slider for the guidance scale w; samples, class purity, spread and off-data share
     Widgets.c11pipe      animation: the text-to-image pipeline step by step (prompt, tokens, text encoder,
                          latent noise, guided denoising, decoder, image)
     Widgets.c11strength  image-to-image on the same toy: noise an input to the start step set by the strength,
                          then denoise toward the prompt's class; how far the result moves
   The toy model matches tools/figures/fig115.py and the section's Python: class 0 (blue) N((-1.6, 1.0), 0.45^2 I),
   class 1 (orange) 0.5 N((1.4, 1.2), .) + 0.5 N((0.2, -1.3), .), class 2 (teal) N((-1.2, -1.6), .); equal class
   priors; variance-preserving diffusion with a linear beta schedule from 1e-4 to 0.02 over T = 1000 steps; the
   exact score of the noised mixture gives the exact noise prediction; DDIM (deterministic) sampling.
   Contract: Widgets.NAME(el, ctx) -> { redraw(), onSlide(), destroy() }.
   Pure logic lives in Widgets.c11elib so it can be tested with node (require this file). */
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
  function normal(rnd) { let u = 0; while (u === 0) u = rnd(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rnd()); }

  const CL = [
    [[1.0, -1.6, 1.0, 0.45]],
    [[0.5, 1.4, 1.2, 0.45], [0.5, 0.2, -1.3, 0.45]],
    [[1.0, -1.2, -1.6, 0.45]]
  ];
  const ALL = CL.flatMap(cs => cs.map(([w, mx, my, s]) => [w / 3, mx, my, s]));
  const ABAR = (() => { const a = new Float64Array(1000); let p = 1; for (let t = 0; t < 1000; t++) { p *= 1 - (1e-4 + (0.02 - 1e-4) * t / 999); a[t] = p; } return a; })();

  // score of the noised mixture at (x, y); noise level ab = alpha-bar
  function score(x, y, ab, cs) {
    let mx = -Infinity; const L = [], G = [];
    const sab = Math.sqrt(ab);
    for (const [w, ux, uy, s] of cs) {
      const v = ab * s * s + 1 - ab, dx = x - sab * ux, dy = y - sab * uy;
      const l = Math.log(w) - (dx * dx + dy * dy) / (2 * v) - Math.log(v);
      L.push(l); G.push([-dx / v, -dy / v]); if (l > mx) mx = l;
    }
    let z = 0, gx = 0, gy = 0;
    for (let k = 0; k < L.length; k++) { const r = Math.exp(L[k] - mx); z += r; gx += r * G[k][0]; gy += r * G[k][1]; }
    return [gx / z, gy / z];
  }
  // guided noise prediction: eps(x, none) + w [eps(x, c) - eps(x, none)]
  function epsGuided(x, y, t, c, w) {
    const ab = ABAR[t], su = score(x, y, ab, ALL), sc = score(x, y, ab, CL[c]);
    const k = -Math.sqrt(1 - ab);
    return [k * (su[0] + w * (sc[0] - su[0])), k * (su[1] + w * (sc[1] - su[1]))];
  }
  function stepTimes(steps, t0) {
    const ts = [];
    for (let i = 0; i <= steps; i++) ts.push(Math.round(t0 * i / steps));
    return [...new Set(ts)].sort((a, b) => b - a);
  }
  // DDIM from t0 down to 0 for every point of P (array of [x, y]); returns the whole trajectory if keep is set
  function ddim(P, c, w, steps, t0, keep) {
    const ts = stepTimes(steps, t0 == null ? 999 : t0), traj = keep ? [P.map(p => p.slice())] : null;
    let X = P.map(p => p.slice());
    for (let i = 0; i < ts.length; i++) {
      const t = ts[i], ab = ABAR[t], abp = i + 1 < ts.length ? ABAR[ts[i + 1]] : 1;
      X = X.map(([x, y]) => {
        const e = epsGuided(x, y, t, c, w);
        const x0 = (x - Math.sqrt(1 - ab) * e[0]) / Math.sqrt(ab), y0 = (y - Math.sqrt(1 - ab) * e[1]) / Math.sqrt(ab);
        return [Math.sqrt(abp) * x0 + Math.sqrt(1 - abp) * e[0], Math.sqrt(abp) * y0 + Math.sqrt(1 - abp) * e[1]];
      });
      if (keep) traj.push(X.map(p => p.slice()));
    }
    return keep ? traj : X;
  }
  function logp0(x, y, cs) {
    let mx = -Infinity;
    const L = cs.map(([w, ux, uy, s]) => { const l = Math.log(w) - ((x - ux) ** 2 + (y - uy) ** 2) / (2 * s * s) - Math.log(2 * Math.PI * s * s); if (l > mx) mx = l; return l; });
    return mx + Math.log(L.reduce((a, l) => a + Math.exp(l - mx), 0));
  }
  const classOf = (x, y) => { let b = 0, bl = -Infinity; CL.forEach((cs, k) => { const l = logp0(x, y, cs); if (l > bl) { bl = l; b = k; } }); return b; };
  function sampleTrue(c, n, rnd) {
    const cs = CL[c], out = [];
    for (let i = 0; i < n; i++) {
      let u = rnd(), k = 0; while (k < cs.length - 1 && u > cs[k][0]) { u -= cs[k][0]; k++; }
      const [, ux, uy, s] = cs[k]; out.push([ux + s * normal(rnd), uy + s * normal(rnd)]);
    }
    return out;
  }
  const rms = P => { const n = P.length, mx = P.reduce((a, p) => a + p[0], 0) / n, my = P.reduce((a, p) => a + p[1], 0) / n; return Math.sqrt(P.reduce((a, p) => a + (p[0] - mx) ** 2 + (p[1] - my) ** 2, 0) / n / 2); };
  // per class: the spread of real data, and the 1 % quantile of its log density (below it = outside the class)
  const REF = CL.map((cs, c) => {
    const P = sampleTrue(c, 6000, mulberry32(100 + c)), lp = P.map(p => logp0(p[0], p[1], cs)).sort((a, b) => a - b);
    return { sd: rms(P), thr: lp[Math.floor(0.01 * lp.length)] };
  });
  function stats(P, c) {
    let inc = 0, off = 0;
    for (const [x, y] of P) { if (classOf(x, y) === c) inc++; if (logp0(x, y, CL[c]) < REF[c].thr) off++; }
    return { inclass: inc / P.length, spread: rms(P) / REF[c].sd, off: off / P.length };
  }
  function noisePoints(n, seed) { const r = mulberry32(seed), P = []; for (let i = 0; i < n; i++) P.push([normal(r), normal(r)]); return P; }

  // procedural picture "a red sun over blue hills": RGB in [0, 1]; u, v in [0, 1] (v down)
  function picture(u, v) {
    const hill = 0.62 + 0.08 * Math.sin(u * 7.0 + 0.6) + 0.04 * Math.sin(u * 17);
    const sun = Math.hypot(u - 0.68, v - 0.3) < 0.13;
    if (v > hill) { const d = v - hill; return [0.18 + 0.1 * d, 0.32 + 0.25 * d, 0.62 - 0.2 * d]; }
    if (sun) return [0.93, 0.27, 0.18];
    return [0.98 - 0.25 * v, 0.83 - 0.3 * v, 0.62 + 0.25 * v];
  }

  W.c11elib = { CL, ABAR, score, epsGuided, ddim, stepTimes, logp0, classOf, sampleTrue, stats, REF, noisePoints, picture, mulberry32, normal };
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
  if (!document.getElementById('c11e-style')) {
    const st = document.createElement('style'); st.id = 'c11e-style';
    st.textContent = `
.c11e canvas { width: 100%; display: block; }
.c11e-hint { font: 500 .78em var(--ui); color: var(--ink-2); margin-left: auto; }
.c11e-seg { display: flex; flex-wrap: wrap; gap: .3em; }
.c11e-seg .btn { flex: 1 1 auto; }
.c11e-seg .btn[aria-pressed="true"] { background: var(--p-blue); border-color: var(--p-blue); color: #fff; }
.c11e-legend { display: flex; flex-wrap: wrap; gap: .3em 1em; font: 600 .76em var(--ui); color: var(--ink-2); margin-top: .35em; }
.c11e-legend i { display: inline-block; width: .8em; height: .8em; border-radius: 50%; vertical-align: -.05em; margin-right: .35em; }
.c11e-msg { font: 400 .8em/1.45 var(--ui); background: var(--sunk); border-radius: 6px; padding: .45em .6em; min-height: 5.8em; }
.c11e-msg b { color: var(--ink); }
.c11e-chips { display: flex; flex-wrap: wrap; gap: .25em; }
.c11e-chips span { font: 600 .7em var(--ui); padding: .2em .5em; border-radius: 1em; border: 1px solid var(--line); color: var(--ink-2); }
.c11e-chips span.on { background: var(--p-blue); border-color: var(--p-blue); color: #fff; }
.c11e-chips span.done { border-color: var(--p-blue); color: var(--ink); }
.c11e-small { display: flex; gap: .6em; align-items: center; font: 500 .76em var(--ui); color: var(--ink-2); min-height: 4.8em; }
.bench .c11e-small canvas { width: 4.6em; height: 4.6em; image-rendering: pixelated; border-radius: 4px; border: 1px solid var(--line); flex: none; }
`;
    document.head.appendChild(st);
  }
  function shell(el, key, title, hint) {
    el.textContent = '';
    el.classList.add('c11e');
    const n = ++uid, id = s => `c11e${key}${n}-${s}`;
    const head = mk('div', 'bench-h'), b = mk('b');
    b.textContent = el.dataset.title || title;
    head.append(b, mk('span', 'c11e-hint', hint || ''));
    const body = mk('div', 'bench-b'), vis = mk('div'), panel = mk('div', 'panel');
    body.append(vis, panel);
    el.append(head, body);
    return { id, vis, panel };
  }
  function canvas(label) { const cv = mk('canvas'); cv.setAttribute('role', 'img'); cv.setAttribute('aria-label', label); return cv; }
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
    const row = mk('div', 'btns c11e-seg');
    row.setAttribute('role', 'group'); row.setAttribute('aria-label', label);
    const bs = options.map(([v, text]) => {
      const b = mk('button', 'btn'); b.type = 'button'; b.textContent = text; b.id = ui.id('s' + (++seq));
      b.setAttribute('aria-pressed', String(v === value));
      b.addEventListener('click', () => { bs.forEach(x => x.setAttribute('aria-pressed', String(x === b))); onChange(v); });
      row.append(b); return b;
    });
    ui.panel.append(row);
    return { row, set(v) { bs.forEach((b, i) => b.setAttribute('aria-pressed', String(options[i][0] === v))); } };
  }
  function buttons(parent, ui, list) {
    const row = mk('div', 'btns');
    const out = list.map(([text, primary, fn]) => {
      const b = mk('button', 'btn' + (primary ? ' primary' : '')); b.type = 'button'; b.textContent = text; b.id = ui.id('b' + (++seq));
      b.addEventListener('click', fn); row.append(b); return b;
    });
    parent.append(row);
    return out;
  }
  function metrics(ui, labels) {
    const box = mk('div', 'metrics');
    const out = labels.map(l => { const d = mk('div'), b = mk('b', null, '–'), s = mk('span', null, l); d.append(s, b); box.append(d); return b; });
    ui.panel.append(box);
    return out;
  }
  function legend(parent, items) {
    const lg = mk('div', 'c11e-legend');
    items.forEach(([tok, text]) => { const s = mk('span'), i = mk('i'); i.style.background = `var(${tok})`; s.append(i, document.createTextNode(text)); lg.append(s); });
    parent.append(lg);
  }
  const CCOL = ['--p-blue', '--p-orange', '--p-teal'], CNAME = ['blue', 'orange', 'teal'];
  const pct = v => Math.round(v * 100) + ' %';
  // the plane of the toy model: backdrop with the class regions (two-sigma circles)
  function plane(cv, aspect) {
    const { ctx: c, w, h } = G().fit(cv, aspect);
    c.clearRect(0, 0, w, h);
    const S = h / 7.0, cx = w / 2 - 0.25 * S, cy = h / 2 - 0.3 * S;
    const X = x => cx + x * S, Y = y => cy - y * S;
    c.fillStyle = css('--sunk'); c.fillRect(0, 0, w, h);
    CL.forEach((cs, k) => cs.forEach(([, ux, uy, s]) => {
      c.fillStyle = css(CCOL[k] + '-soft'); c.strokeStyle = css(CCOL[k]); c.lineWidth = 1.2; c.setLineDash([4, 4]);
      c.beginPath(); c.arc(X(ux), Y(uy), 2 * s * S, 0, 7); c.fill(); c.stroke(); c.setLineDash([]);
    }));
    return { c, w, h, X, Y, S };
  }
  function dot(c, x, y, r, col) { c.fillStyle = col; c.beginPath(); c.arc(x, y, r, 0, 7); c.fill(); }

  /* ================= c11guide ================= */
  W.c11guide = function (el) {
    const L = W.c11elib;
    const ui = shell(el, 'guide', 'Classifier-free guidance', 'dashed rings: where real data of each class lies');
    const cv = canvas('Three classes of points in the plane, blue, orange and teal, shown as dashed rings. Samples from the diffusion model, guided toward the chosen class with guidance scale w, are drawn as dots colored by the class they fall in.');
    ui.vis.append(cv);
    legend(ui.vis, [['--p-blue', 'blue class'], ['--p-orange', 'orange class (two blobs)'], ['--p-teal', 'teal class']]);
    let target = 1, w = 1, seed = 11, noise = L.noisePoints(400, seed), traj = null, frame = 0, raf = 0, seen = null;
    segmented(ui, 'Prompt: the class to generate', [[0, 'Blue'], [1, 'Orange'], [2, 'Teal']], target, v => { target = v; compute(); });
    slider(ui, 'w', 'guidance scale w', { min: 0, max: 10, step: 0.5, value: w, fmt: v => v.toFixed(1) }, v => { w = v; compute(); });
    buttons(ui.panel, ui, [['Play the sampler', true, () => play()], ['New noise', false, () => { seed++; noise = L.noisePoints(400, seed); compute(); }]]);
    const m = metrics(ui, ['in the class', 'spread (data = 1.00)', 'outside the class']);
    const msgEl = mk('div', 'c11e-msg'); ui.panel.append(msgEl);
    function stop() { cancelAnimationFrame(raf); raf = 0; }
    function compute() {
      stop();
      traj = L.ddim(noise, target, w, 40, 999, true); frame = traj.length - 1;
      const st = L.stats(traj[frame], target);
      m[0].textContent = pct(st.inclass); m[1].textContent = st.spread.toFixed(2); m[2].textContent = pct(st.off);
      const nm = CNAME[target];
      msgEl.innerHTML = w === 0 ? `<b>w = 0: no prompt.</b> The model ignores the condition and samples all three classes; only about a third land in ${nm}.`
        : w <= 1.5 ? `<b>w ≈ 1: plain conditional sampling.</b> Samples follow the ${nm} data, with its full spread${target === 1 ? ' and both blobs' : ''}.`
        : w <= 4 ? `<b>Moderate guidance.</b> Every sample is clearly ${nm}; the cloud tightens and moves away from the other classes${target === 1 ? ', and the lower blob, next to teal, thins out' : ''}.`
        : `<b>Strong guidance.</b> Samples bunch together at the far edge of the class, and some leave the data altogether: very “${nm}”, but no longer varied or realistic.`;
      draw();
    }
    function play() {
      stop();
      if (reduced()) { frame = traj.length - 1; draw(); return; }
      let t0 = 0;
      const f = now => {
        if (!cv.offsetParent) { frame = traj.length - 1; stop(); return; }
        if (!t0) t0 = now;
        const u = Math.min(1, (now - t0) / 2600);
        frame = Math.round(u * (traj.length - 1)); draw();
        raf = u < 1 ? requestAnimationFrame(f) : 0;
      };
      raf = requestAnimationFrame(f);
    }
    function draw() {
      if (!cv.offsetParent && cv.width) return;
      const { c, X, Y, w: cw, h: ch } = plane(cv, 1.7);
      const pts = traj[frame], last = frame === traj.length - 1;
      const cols = CCOL.map(k => css(k)), gray = css('--ink-2');
      for (const [x, y] of pts) dot(c, X(x), Y(y), 2.3, last ? cols[L.classOf(x, y)] : gray);
      c.fillStyle = css('--ink'); c.font = '600 13px ' + css('--ui'); c.textAlign = 'right';
      c.fillText(last ? `samples, w = ${w.toFixed(1)}` : `denoising: step ${frame} of ${traj.length - 1}`, cw - 10, ch - 10);
    }
    compute();
    seen = whenSeen(el, () => { if (!reduced()) play(); });
    return { redraw: draw, onSlide: draw, destroy() { stop(); seen && seen.disconnect(); } };
  };

  /* ================= c11strength ================= */
  W.c11strength = function (el) {
    const L = W.c11elib;
    const ui = shell(el, 'str', 'Image-to-image: the strength', 'star: your input · dots: results');
    const cv = canvas('The toy plane. A star marks the input, a blue-class point. Hollow circles show it after adding noise up to the start step; dots show where denoising toward the orange prompt takes each one.');
    ui.vis.append(cv);
    legend(ui.vis, [['--ink-2', 'noisy starting points'], ['--p-orange', 'results in the prompt class'], ['--p-blue', 'results still blue']]);
    const IN = [-1.6, 1.0], N = 50, GW = 1;
    let s = 0.5, ends = [], starts = [];
    slider(ui, 's', 'strength', { min: 0, max: 1, step: 0.05, value: s, fmt: v => v.toFixed(2) }, v => { s = v; compute(); });
    const small = mk('div', 'c11e-small'), pic = mk('canvas'), cap = mk('span');
    pic.width = 40; pic.height = 40; pic.setAttribute('role', 'img'); pic.setAttribute('aria-label', 'A small picture of a red sun over blue hills, with noise added up to the start step.');
    small.append(pic, cap); ui.panel.append(small);
    const m = metrics(ui, ['steps rerun', 'land in the prompt class', 'moved (mean distance)']);
    const msgEl = mk('div', 'c11e-msg'); ui.panel.append(msgEl);
    const rnd = L.mulberry32(77), EPS = Array.from({ length: 120 }, () => [L.normal(rnd), L.normal(rnd)]);
    const r2 = L.mulberry32(78), PN = Array.from({ length: 40 * 40 * 3 }, () => L.normal(r2));
    function compute() {
      const k = Math.round(s * N), t0 = Math.round(s * 999);
      if (k === 0) { starts = EPS.map(() => IN.slice()); ends = starts; }
      else {
        const ab = L.ABAR[t0];
        starts = EPS.map(([a, b]) => [Math.sqrt(ab) * IN[0] + Math.sqrt(1 - ab) * a, Math.sqrt(ab) * IN[1] + Math.sqrt(1 - ab) * b]);
        ends = L.ddim(starts, 1, GW, k, t0, false);
      }
      const inc = ends.filter(([x, y]) => L.classOf(x, y) === 1).length / ends.length;
      const mv = ends.reduce((a, [x, y]) => a + Math.hypot(x - IN[0], y - IN[1]), 0) / ends.length;
      m[0].textContent = `${k} of ${N}`; m[1].textContent = pct(inc); m[2].textContent = mv.toFixed(2);
      cap.textContent = k === 0 ? 'start: your picture, untouched' : `start: your picture with the noise of step ${t0} of 1000`;
      msgEl.innerHTML = k === 0 ? '<b>Strength 0.</b> No noise, no steps: the output is the input.'
        : inc < 0.2 ? '<b>Low strength.</b> Only a little noise is added, so a few steps bring it back close to the input: the prompt can change details, not the class.'
        : inc < 0.9 ? '<b>Middle strength.</b> Enough noise that some runs switch to the prompt’s class and some stay near the input: edits keep the layout but change content.'
        : '<b>High strength.</b> The input is drowned in noise; the result follows the prompt and barely remembers the input.';
      draw(); drawPic(t0, k);
    }
    function drawPic(t0, k) {
      const c = pic.getContext('2d'), im = c.createImageData(40, 40), ab = k === 0 ? 1 : L.ABAR[t0];
      for (let j = 0; j < 40; j++) for (let i = 0; i < 40; i++) {
        const p = L.picture(i / 39, j / 39), o = (j * 40 + i) * 4;
        for (let ch = 0; ch < 3; ch++) {
          const v = 2 * p[ch] - 1, nv = Math.sqrt(ab) * v + Math.sqrt(1 - ab) * PN[(j * 40 + i) * 3 + ch];
          im.data[o + ch] = Math.max(0, Math.min(255, Math.round((nv + 1) * 127.5)));
        }
        im.data[o + 3] = 255;
      }
      c.putImageData(im, 0, 0);
    }
    function draw() {
      if (!cv.offsetParent && cv.width) return;
      const { c, X, Y, w: cw, h: ch } = plane(cv, 1.7);
      c.strokeStyle = css('--line'); c.lineWidth = 1;
      starts.forEach((p, i) => { if (i % 3 === 0) { c.beginPath(); c.moveTo(X(p[0]), Y(p[1])); c.lineTo(X(ends[i][0]), Y(ends[i][1])); c.stroke(); } });
      c.strokeStyle = css('--ink-2'); c.lineWidth = 1.2;
      starts.forEach(p => { c.beginPath(); c.arc(X(p[0]), Y(p[1]), 2.6, 0, 7); c.stroke(); });
      const cols = CCOL.map(k => css(k));
      ends.forEach(([x, y]) => dot(c, X(x), Y(y), 2.6, cols[L.classOf(x, y)]));
      const sx = X(IN[0]), sy = Y(IN[1]); c.fillStyle = css('--ink'); c.beginPath();
      for (let i = 0; i < 10; i++) { const a = -Math.PI / 2 + i * Math.PI / 5, r = i % 2 ? 4 : 9; c.lineTo(sx + r * Math.cos(a), sy + r * Math.sin(a)); }
      c.closePath(); c.fill();
      c.font = '600 13px ' + css('--ui'); c.textAlign = 'right';
      c.fillText('prompt: orange (w = 1)', cw - 10, ch - 10);
    }
    compute();
    return { redraw: () => draw(), onSlide: () => draw(), destroy() {} };
  };

  /* ================= c11pipe ================= */
  W.c11pipe = function (el) {
    const L = W.c11elib;
    const ui = shell(el, 'pipe', 'From a prompt to a picture', 'sizes of Stable Diffusion 1.5');
    const cv = canvas('The text-to-image pipeline: prompt, text encoder, denoising U-Net in latent space with guidance, decoder, image. The current stage is highlighted and shown in detail below.');
    ui.vis.append(cv);
    const STAGES = [
      ['Prompt', 'You type a prompt: <b>“a red sun over blue hills, watercolor”</b>. Nothing has been computed yet.'],
      ['Tokens', 'The tokenizer cuts the prompt into tokens and pads the list to a fixed length of <b>77</b>. An empty prompt is encoded too, for guidance.'],
      ['Text encoder', 'The CLIP text encoder turns the tokens into <b>77 vectors of 768 numbers</b>: the keys and values for cross-attention.'],
      ['Noise', 'Sampling starts from pure Gaussian noise in latent space: <b>64 × 64 × 4 = 16,384 numbers</b>, not the 786,432 of the final image.'],
      ['Denoise', 'The U-Net removes noise step by step. Each of the <b>50</b> steps runs it twice, with and without the prompt, and mixes the two with guidance: <b>100</b> network evaluations.'],
      ['Decode', 'The decoder of the autoencoder maps the clean latent back to pixels, <b>512 × 512 × 3</b>. It runs once, at the very end.'],
    ];
    let stage = 0, step = 0, raf = 0, seen = null;
    const chips = mk('div', 'c11e-chips'), chipEls = STAGES.map(([n]) => { const s = mk('span', null, n); chips.append(s); return s; });
    ui.panel.append(chips);
    const [bPrev, bNext] = buttons(ui.panel, ui, [['Previous', false, () => go(stage - 1)], ['Next', true, () => go(stage + 1)], ['Play all', false, () => playAll()]]);
    const st = slider(ui, 'k', 'denoising step', { min: 0, max: 50, step: 1, value: 0, fmt: v => `${v} of 50` }, v => { stop(); stage = 4; step = v; show(); });
    const msgEl = mk('div', 'c11e-msg'); msgEl.style.minHeight = '7.4em'; ui.panel.append(msgEl);
    // a 16 x 16 "latent" in 4 channels made from the picture, and fixed noise
    const LAT = [], r = L.mulberry32(5), NZ = [];
    for (let j = 0; j < 16; j++) for (let i = 0; i < 16; i++) {
      const p = L.picture((i + .5) / 16, (j + .5) / 16);
      LAT.push([p[0] + p[1] + p[2] - 1.5, 2 * (p[0] - p[2]), 2 * (p[1] - 0.5), 2 * (p[2] - p[0] * 0.5) - 0.5]);
      NZ.push([0, 1, 2, 3].map(() => L.normal(r)));
    }
    const TS = L.stepTimes(50, 999);
    function stop() { cancelAnimationFrame(raf); raf = 0; }
    function go(k) { stop(); stage = Math.max(0, Math.min(STAGES.length - 1, k)); step = stage < 4 ? 0 : stage === 4 ? step : 50; st.set(step); show(); }
    function playAll() {
      stop();
      if (reduced()) { stage = 5; step = 50; st.set(step); show(); return; }
      let t0 = 0;
      const f = now => {
        if (!cv.offsetParent) { stage = 5; step = 50; st.set(step); show(); stop(); return; }
        if (!t0) t0 = now;
        const u = (now - t0) / 1000;
        if (u < 4) { stage = Math.floor(u); step = 0; }
        else if (u < 7) { stage = 4; step = Math.round((u - 4) / 3 * 50); }
        else { stage = 5; step = 50; }
        st.set(step); show();
        raf = u < 7.6 ? requestAnimationFrame(f) : 0;
      };
      raf = requestAnimationFrame(f);
    }
    function show() {
      chipEls.forEach((c, i) => { c.className = i === stage ? 'on' : i < stage ? 'done' : ''; });
      bPrev.disabled = stage === 0; bNext.disabled = stage === STAGES.length - 1;
      msgEl.innerHTML = STAGES[stage][1] + (stage === 4 ? ` <br>Now at step ${step} of 50.` : '');
      draw();
    }
    function draw() {
      if (!cv.offsetParent && cv.width) return;
      const { ctx: c, w, h } = G().fit(cv, 1.8);
      c.clearRect(0, 0, w, h);
      const ink = css('--ink'), ink2 = css('--ink-2'), uif = css('--ui');
      const B = [['prompt', '--p-slate'], ['text encoder', '--p-gold'], ['U-Net × 50', '--p-blue'], ['decoder', '--p-purple'], ['image', '--p-rose']];
      const bw = (w - 20 - 4 * 18) / 5, by = 8, bh = Math.min(46, h * 0.17);
      const active = stage <= 1 ? 0 : stage === 2 ? 1 : stage <= 4 ? 2 : 4;
      B.forEach(([name, tok], i) => {
        const x = 10 + i * (bw + 18), on = i === active || (stage === 5 && i === 3);
        c.globalAlpha = on || i < active ? 1 : 0.45;
        c.fillStyle = css(tok + '-soft'); c.strokeStyle = css(tok); c.lineWidth = on ? 3 : 1.2;
        c.beginPath(); if (c.roundRect) c.roundRect(x, by, bw, bh, 8); else c.rect(x, by, bw, bh); c.fill(); c.stroke();
        c.fillStyle = ink; c.font = `600 ${Math.max(10, Math.min(13, bw / 8))}px ${uif}`; c.textAlign = 'center';
        c.fillText(name, x + bw / 2, by + bh / 2 + 4);
        if (i < 4) {
          c.strokeStyle = ink2; c.fillStyle = ink2; c.lineWidth = 1.5;
          c.beginPath(); c.moveTo(x + bw + 3, by + bh / 2); c.lineTo(x + bw + 12, by + bh / 2); c.stroke();
          c.beginPath(); c.moveTo(x + bw + 16, by + bh / 2); c.lineTo(x + bw + 10, by + bh / 2 - 4); c.lineTo(x + bw + 10, by + bh / 2 + 4); c.closePath(); c.fill();
        }
        c.globalAlpha = 1;
      });
      const top = by + bh + 16, dh = h - top - 6;
      c.fillStyle = css('--sunk'); c.fillRect(6, top, w - 12, dh);
      c.textAlign = 'left'; c.fillStyle = ink;
      const words = ['a', 'red', 'sun', 'over', 'blue', 'hills', ',', 'water', 'color'];
      if (stage === 0) {
        c.font = `500 ${Math.min(22, w / 26)}px ${uif}`; c.textAlign = 'center';
        c.fillText('“a red sun over blue hills, watercolor”', w / 2, top + dh / 2 + 6);
      } else if (stage === 1) {
        const all = ['<start>', ...words, '<end>'], pw = (w - 40) / 13;
        all.concat(['<pad>', '…']).forEach((t, i) => {
          const x = 20 + i * pw, y = top + dh / 2 - 16, pad = i > all.length - 1;
          c.fillStyle = css(pad ? '--line' : '--p-slate-soft'); c.strokeStyle = css('--p-slate'); c.lineWidth = 1;
          c.beginPath(); c.rect(x, y, pw - 4, 32); c.fill(); c.stroke();
          c.fillStyle = ink; c.font = `600 ${Math.max(9, Math.min(12, pw / 5))}px ${uif}`; c.textAlign = 'center'; c.fillText(t, x + (pw - 4) / 2, y + 20);
        });
        c.fillStyle = ink2; c.font = `500 12px ${uif}`; c.textAlign = 'center';
        c.fillText(`${all.length} tokens, padded to 77`, w / 2, top + dh - 14);
      } else if (stage === 2) {
        const rows = 11, cols = 48, cw = (w - 60) / cols, ch = (dh - 34) / rows, rr = L.mulberry32(9);
        for (let i = 0; i < rows; i++) for (let j = 0; j < cols; j++) {
          const v = L.normal(rr); c.fillStyle = css(v > 0 ? '--p-gold' : '--p-blue'); c.globalAlpha = Math.min(1, 0.15 + Math.abs(v) * 0.4);
          c.fillRect(30 + j * cw, top + 10 + i * ch, cw - 1, ch - 1);
        }
        c.globalAlpha = 1; c.fillStyle = ink2; c.font = `500 12px ${uif}`; c.textAlign = 'center';
        c.fillText('11 of the 77 token vectors, 48 of their 768 numbers each', w / 2, top + dh - 8);
      } else {
        const k = stage === 3 ? 0 : step, t = k >= 50 ? -1 : TS[Math.min(k, TS.length - 1)];
        const ab = t < 0 ? 1 : L.ABAR[t];
        const cell = Math.min((dh - 30) / 16, (w * 0.62) / (4 * 16 + 6));
        for (let chn = 0; chn < 4; chn++) {
          const ox = 14 + chn * (16 * cell + 6);
          for (let j = 0; j < 16; j++) for (let i = 0; i < 16; i++) {
            const q = j * 16 + i, v = Math.sqrt(ab) * LAT[q][chn] + Math.sqrt(1 - ab) * NZ[q][chn];
            c.fillStyle = css(v > 0 ? '--p-green' : '--p-purple'); c.globalAlpha = Math.min(1, 0.12 + Math.abs(v) * 0.45);
            c.fillRect(ox + i * cell, top + 8 + j * cell, cell, cell);
          }
        }
        c.globalAlpha = 1; c.fillStyle = ink2; c.font = `500 12px ${uif}`; c.textAlign = 'left';
        c.fillText(stage === 3 ? 'latent: pure noise, 4 channels' : `latent after ${k} of 50 steps`, 14, top + dh - 6);
        const ix = 14 + 4 * (16 * cell + 6) + 10, iw = Math.max(20, Math.min(w - ix - 12, dh - 30));
        if (stage === 5) {
          const n = 48, px = iw / n;
          for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
            const p = L.picture((i + .5) / n, (j + .5) / n); c.fillStyle = `rgb(${p.map(v => Math.round(v * 255)).join(',')})`;
            c.fillRect(ix + i * px, top + 8 + j * px, Math.ceil(px), Math.ceil(px));
          }
          c.fillStyle = ink2; c.fillText('decoded: 512 × 512 × 3', ix, top + dh - 6);
        } else {
          c.strokeStyle = css('--line'); c.setLineDash([5, 4]); c.strokeRect(ix, top + 8, iw, iw); c.setLineDash([]);
          c.fillStyle = ink2; c.textAlign = 'center'; c.fillText('no pixels yet', ix + iw / 2, top + 8 + iw / 2);
        }
      }
    }
    show();
    seen = whenSeen(el, () => { if (!reduced()) playAll(); });
    return { redraw: draw, onSlide: draw, destroy() { stop(); seen && seen.disconnect(); } };
  };
})();
