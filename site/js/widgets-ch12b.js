/* Chapter 12, section 12.2 (autoencoders and variational autoencoders).
     Widgets.c12latent  the 2-number latent space of a trained autoencoder or VAE (400 held-out digits drawn
                        at their codes); drag the cursor and the decoder draws the 8 x 8 image for that point
     Widgets.c12reparam animation of a forward and a backward pass through a VAE: with a sampling node the
                        gradient stops at z; with z = mu + sigma * eps it reaches the encoder
     Widgets.c12beta    the beta trade-off: latent codes and a 7 x 7 grid of decoded prior samples for the
                        autoencoder and for VAEs trained with beta = 0.1, 1, 2 and 4
   Data: window.C12DIGITS (site/js/data-ch12-digits.js, written by tools/figures/ch12_digits.py).
   Decoder: g = relu(z V1 + c1), x = sigmoid(g V2 + c2).
   Contract: Widgets.NAME(el, ctx) -> { redraw(), onSlide(), destroy() }. */
(function () {
  'use strict';
  const root = typeof window !== 'undefined' ? window : globalThis;
  const W = (root.Widgets = root.Widgets || {});

  /* ================= pure logic ================= */
  function decode(model, z) {
    const d = model.dec, H = d.c1.length, out = new Array(64);
    const g = new Array(H);
    for (let j = 0; j < H; j++) g[j] = Math.max(0, z[0] * d.V1[0][j] + z[1] * d.V1[1][j] + d.c1[j]);
    for (let k = 0; k < 64; k++) {
      let a = d.c2[k];
      for (let j = 0; j < H; j++) if (g[j]) a += g[j] * d.V2[j][k];
      out[k] = 1 / (1 + Math.exp(-a));
    }
    return out;
  }
  function nearest(codes, z) {
    let best = Infinity, lab = -1;
    for (const c of codes) { const d = (c[0] - z[0]) ** 2 + (c[1] - z[1]) ** 2; if (d < best) { best = d; lab = c[2]; } }
    return { dist: Math.sqrt(best), label: lab };
  }
  // a square box around the codes (center and half-width), padded
  function extent(codes) {
    let a = Infinity, b = -Infinity, c = Infinity, d = -Infinity;
    for (const p of codes) { a = Math.min(a, p[0]); b = Math.max(b, p[0]); c = Math.min(c, p[1]); d = Math.max(d, p[1]); }
    const half = Math.max(b - a, d - c, 4.4) / 2 * 1.08;
    return { cx: (a + b) / 2, cy: (c + d) / 2, half };
  }
  function mulberry32(a) {
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function normal(rnd) { let u = 0; while (u === 0) u = rnd(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rnd()); }
  W.c12blib = { decode, nearest, extent, mulberry32, normal };
  if (typeof document === 'undefined') return;

  /* ================= shared DOM helpers ================= */
  const G = () => root.GD;
  const css = n => G().css(n);
  const reduced = () => (G() && G().reducedMotion) ? G().reducedMotion() : false;
  const data = () => root.C12DIGITS;
  const mk = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
  let uid = 0, seq = 0;
  const DCOL = ['--p-blue', '--p-orange', '--p-green', '--p-rose', '--p-purple', '--p-gold', '--p-teal', '--p-slate', '--maroon-ink', '--ink-2'];
  function whenSeen(el, cb) {
    if (!('IntersectionObserver' in root)) { cb(); return { disconnect() {} }; }
    const io = new IntersectionObserver(es => { if (es.some(e => e.isIntersecting)) { io.disconnect(); cb(); } }, { threshold: 0.35 });
    io.observe(el);
    return io;
  }
  if (!document.getElementById('c12b-style')) {
    const st = document.createElement('style'); st.id = 'c12b-style';
    st.textContent = `
.c12b canvas { width: 100%; display: block; }
.c12b canvas.c12b-drag { touch-action: none; cursor: crosshair; }
.c12b canvas:focus-visible { outline: 2px solid var(--p-blue); outline-offset: 2px; }
.c12b-hint { font: 500 .78em var(--ui); color: var(--ink-2); margin-left: auto; }
.c12b-seg { display: flex; flex-wrap: wrap; gap: .3em; }
.c12b-seg .btn { flex: 1 1 auto; }
.c12b-seg .btn[aria-pressed="true"] { background: var(--p-blue); border-color: var(--p-blue); color: #fff; }
.c12b-msg { font: 400 .8em/1.45 var(--ui); background: var(--sunk); border-radius: 6px; padding: .45em .6em; display: grid; }
.c12b-msg > div { grid-area: 1 / 1; }
.c12b-msg > div.off { visibility: hidden; }
.c12b .metrics b { white-space: nowrap; }
.c12b-msg b { color: var(--ink); }
.c12b-err { font: 500 .85em var(--ui); color: var(--ink-2); padding: 1em; }
`;
    document.head.appendChild(st);
  }
  function shell(el, key, title, hint) {
    el.textContent = '';
    el.classList.add('c12b');
    const n = ++uid, id = s => `c12b${key}${n}-${s}`;
    const head = mk('div', 'bench-h'), b = mk('b');
    b.textContent = el.dataset.title || title;
    head.append(b, mk('span', 'c12b-hint', hint || ''));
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
    return { inp, box, set(v) { inp.value = v; show(); } };
  }
  function segmented(ui, label, options, value, onChange) {
    const row = mk('div', 'btns c12b-seg');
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
    return row;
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
  // every message of a widget stacked in one grid cell, only one visible: the box is always as tall as the longest
  function msgBox(ui, msgs) {
    const box = mk('div', 'c12b-msg'), el = {};
    box.setAttribute('aria-live', 'polite');
    for (const k in msgs) { const d = mk('div', 'off'); d.innerHTML = msgs[k]; d.setAttribute('aria-hidden', 'true'); box.append(d); el[k] = d; }
    ui.panel.append(box);
    let cur = null;
    return key => {
      if (key === cur) return;
      if (cur) { el[cur].classList.add('off'); el[cur].setAttribute('aria-hidden', 'true'); }
      el[key].classList.remove('off'); el[key].removeAttribute('aria-hidden'); cur = key;
    };
  }
  const fmt = (v, d) => (v < 0 ? '−' : '') + Math.abs(v).toFixed(d);
  // an 8 x 8 image as gray squares (ink on surface)
  function drawDigit(c, img, x, y, s) {
    c.fillStyle = css('--surface'); c.fillRect(x, y, s, s);
    c.strokeStyle = css('--line'); c.lineWidth = 1; c.strokeRect(x - .5, y - .5, s + 1, s + 1);
    const p = s / 8, ink = css('--ink');
    c.fillStyle = ink;
    for (let k = 0; k < 64; k++) {
      const v = img[k]; if (v < 0.03) continue;
      c.globalAlpha = Math.min(1, v); c.fillRect(x + (k % 8) * p, y + Math.floor(k / 8) * p, p + .4, p + .4);
    }
    c.globalAlpha = 1;
  }
  // the codes as small colored digits, the prior circle (radius 2) and a frame; returns the map z -> px
  function drawCodes(c, codes, ext, x0, y0, S, opts) {
    const X = v => x0 + (v - (ext.cx - ext.half)) / (2 * ext.half) * S;
    const Y = v => y0 + S - (v - (ext.cy - ext.half)) / (2 * ext.half) * S;
    c.fillStyle = css('--sunk'); c.fillRect(x0, y0, S, S);
    c.strokeStyle = css('--line'); c.lineWidth = 1; c.strokeRect(x0 + .5, y0 + .5, S - 1, S - 1);
    c.save(); c.beginPath(); c.rect(x0, y0, S, S); c.clip();
    // axes through 0
    c.strokeStyle = css('--line'); c.beginPath(); c.moveTo(X(0), y0); c.lineTo(X(0), y0 + S); c.moveTo(x0, Y(0)); c.lineTo(x0 + S, Y(0)); c.stroke();
    // prior N(0, I): radius 2 holds 86 % of its mass
    c.strokeStyle = css('--ink-2'); c.lineWidth = 1.6; c.setLineDash([5, 4]);
    c.beginPath(); c.ellipse(X(0), Y(0), Math.abs(X(2) - X(0)), Math.abs(Y(2) - Y(0)), 0, 0, 7); c.stroke(); c.setLineDash([]);
    const fs = opts && opts.fs || 10;
    c.font = `700 ${fs}px ` + css('--ui'); c.textAlign = 'center'; c.textBaseline = 'middle';
    const cols = DCOL.map(css);
    for (const p of codes) { c.fillStyle = cols[p[2]]; c.fillText(String(p[2]), X(p[0]), Y(p[1])); }
    c.restore();
    c.textBaseline = 'alphabetic';
    return { X, Y };
  }
  function rrect(c, x, y, w, h, r) { c.beginPath(); if (c.roundRect) c.roundRect(x, y, w, h, r); else c.rect(x, y, w, h); }

  /* ================= c12latent ================= */
  W.c12latent = function (el) {
    const L = W.c12blib, DD = data();
    const ui = shell(el, 'lat', 'The latent space of a trained model', 'drag in the map');
    if (!DD) { el.append(mk('div', 'c12b-err', 'The digit models did not load.')); return { redraw() {}, onSlide() {}, destroy() {} }; }
    const cv = canvas('Map of a two-number latent space: 400 held-out digits are drawn as colored numerals at their codes, with a dashed circle for the prior N(0, I). A cursor marks the point you choose; next to the map, the decoder turns that point into an 8 by 8 image.');
    cv.className = 'c12b-drag'; cv.tabIndex = 0;
    ui.vis.append(cv);
    let model = 'ae', z, down = false, geo = null;
    const rnd = L.mulberry32(17);
    const ext = { ae: L.extent(DD.models.ae.codes), vae: L.extent(DD.models.vae.codes) };
    const start = m => { const c = DD.models[m].codes[20]; return [c[0], c[1]]; };   // a held-out 6
    z = start(model);
    segmented(ui, 'Model', [['ae', 'Autoencoder'], ['vae', 'VAE']], model, v => { model = v; z = start(v); draw(); });
    buttons(ui, [['Sample z ~ N(0, I)', true, () => { z = [L.normal(rnd), L.normal(rnd)]; draw(); }]]);
    const m = metrics(ui, ['z = (z₁, z₂)', 'nearest code', 'nearest digit']);
    const say = msgBox(ui, {
      aeHole: '<b>A hole.</b> No training digit was mapped near here, so nothing taught the decoder what to draw: often a smudge or a strange mix.',
      aeNear: '<b>Near real codes.</b> The decoder was trained on points like this, so it draws a digit.',
      aeNearOut: '<b>Near real codes.</b> The decoder was trained on points like this, so it draws a digit. But most codes lie outside the dashed circle, where N(0, I) rarely samples.',
      vaeGap: '<b>A small gap.</b> No code within 0.5, but the clouds around nearby codes covered this point in training, so it still decodes to a digit-like shape.',
      vaeOut: '<b>Outside the data.</b> Far from every code and from the prior: even a VAE decoder is guessing here.',
      vaeNear: '<b>Packed around the origin.</b> The KL term pulled every code toward N(0, I), so the codes fill the dashed circle with few gaps and almost any z you sample decodes to some digit.'
    });
    function setFrom(ev) {
      if (!geo) return;
      const r = cv.getBoundingClientRect(), px = ev.clientX - r.left, py = ev.clientY - r.top;
      const e = ext[model], S = geo.S;
      const u = Math.min(1, Math.max(0, (px - geo.x0) / S)), v = Math.min(1, Math.max(0, (py - geo.y0) / S));
      z = [e.cx - e.half + u * 2 * e.half, e.cy + e.half - v * 2 * e.half];
      draw();
    }
    cv.addEventListener('pointerdown', ev => {
      if (!geo || ev.clientX - cv.getBoundingClientRect().left > geo.x0 + geo.S) return;
      down = true; cv.setPointerCapture(ev.pointerId); setFrom(ev);
    });
    cv.addEventListener('pointermove', ev => { if (down) setFrom(ev); });
    const up = () => { down = false; };
    cv.addEventListener('pointerup', up); cv.addEventListener('pointercancel', up);
    cv.addEventListener('keydown', ev => {
      const st = ext[model].half / 25, k = { ArrowLeft: [-st, 0], ArrowRight: [st, 0], ArrowUp: [0, st], ArrowDown: [0, -st] }[ev.key];
      if (k) {
        ev.preventDefault();
        const e = ext[model], cl = (v, c0) => Math.min(c0 + e.half, Math.max(c0 - e.half, v));
        z = [cl(z[0] + k[0], e.cx), cl(z[1] + k[1], e.cy)]; draw();
      }
    });
    function draw() {
      if (!cv.offsetParent && cv.width) return;
      const { ctx: c, w, h } = G().fit(cv, 1.75);
      c.clearRect(0, 0, w, h);
      const S = h - 8, x0 = 4, y0 = 4, e = ext[model], codes = DD.models[model].codes;
      geo = { x0, y0, S };
      const { X, Y } = drawCodes(c, codes, e, x0, y0, S, { fs: Math.max(9, Math.round(S / 30)) });
      const cx = X(z[0]), cy = Y(z[1]);
      c.strokeStyle = css('--ink'); c.lineWidth = 2;
      c.beginPath(); c.arc(cx, cy, 8, 0, 7); c.moveTo(cx - 13, cy); c.lineTo(cx - 4, cy); c.moveTo(cx + 4, cy); c.lineTo(cx + 13, cy);
      c.moveTo(cx, cy - 13); c.lineTo(cx, cy - 4); c.moveTo(cx, cy + 4); c.lineTo(cx, cy + 13); c.stroke();
      const iw = Math.min(w - S - 24, h * 0.5), ix = S + 16 + (w - S - 16 - iw) / 2, iy = h * 0.22;
      drawDigit(c, L.decode(DD.models[model], z), ix, iy, iw);
      c.fillStyle = css('--ink'); c.font = '600 12px ' + css('--ui'); c.textAlign = 'center';
      c.fillText('decoder output', ix + iw / 2, iy - 10);
      c.fillStyle = css('--ink-2'); c.font = '500 11px ' + css('--ui');
      c.fillText('dashed circle: N(0, I)', ix + iw / 2, iy + iw + 20);
      const nn = L.nearest(codes, z), hole = nn.dist > 0.5;   // the same rule as the table in the notes
      m[0].textContent = `(${fmt(z[0], 1)}, ${fmt(z[1], 1)})`;
      m[1].textContent = nn.dist.toFixed(2) + (hole ? ' far' : '');
      m[2].textContent = String(nn.label);
      const inPrior = z[0] * z[0] + z[1] * z[1] < 4;
      say(model === 'ae' ? (hole ? 'aeHole' : inPrior ? 'aeNear' : 'aeNearOut') : (hole ? (inPrior ? 'vaeGap' : 'vaeOut') : 'vaeNear'));
    }
    draw();
    return { redraw: draw, onSlide: draw, destroy() {} };
  };

  /* ================= c12reparam ================= */
  W.c12reparam = function (el) {
    const L = W.c12blib;
    const ui = shell(el, 'rep', 'Can the gradient get back to the encoder?', 'blue: forward · orange: gradient');
    const cv = canvas('A VAE as a graph of operations: input x, encoder, mean mu and spread sigma, the latent z, decoder and loss. A forward pass flows left to right, then the gradient of the loss flows right to left. With a sampling node the gradient stops at z; with z = mu + sigma times epsilon it continues to mu, sigma and the encoder.');
    ui.vis.append(cv);
    let mode = 'sample', s = 9, raf = 0, eps = 0.62, seen = null;
    const rnd = L.mulberry32(5), MU = 0.8, SG = 0.5;
    segmented(ui, 'How z is made', [['sample', 'z sampled'], ['rep', 'z = μ + σ·ε']], mode, v => { mode = v; play(); });
    const ss = slider(ui, 's', 'step of the pass', { min: 0, max: 9, step: 0.01, value: s, fmt: v => v < 5 ? 'forward' : 'backward' }, v => { stop(); s = v; draw(); });
    buttons(ui, [['Play', true, () => { eps = Math.round(L.normal(rnd) * 100) / 100; play(); }]]);
    const m = metrics(ui, ['z (μ = 0.8, σ = 0.5)', '∂z/∂μ', '∂z/∂σ']);
    const say = msgBox(ui, {
      s0: '<b>Sampling inside the network.</b> The forward pass works: draw z from N(μ, σ²), decode, compute the loss.',
      s1: '<b>No way back.</b> z is a random draw, not a formula in μ and σ, so ∂z/∂μ and ∂z/∂σ are not defined. The encoder gets no gradient and cannot learn.',
      r0: '<b>Move the randomness outside.</b> Draw ε from N(0, 1) first; then z = μ + σ·ε is an ordinary formula.',
      r1: '<b>The gradient flows.</b> ∂z/∂μ = 1 and ∂z/∂σ = ε, so the loss gradient reaches μ, σ and the encoder. Same distribution for z, now trainable.'
    });
    const N = {
      x: [0.05, 0.42, 'x'], enc: [0.19, 0.42, 'encoder'], mu: [0.35, 0.2, 'μ'], sg: [0.35, 0.64, 'σ'],
      z: [0.56, 0.42, 'z'], eps: [0.47, 0.88, 'ε ~ N(0, 1)'], dec: [0.76, 0.42, 'decoder'], loss: [0.93, 0.42, 'loss']
    };
    const FWD = [[['x', 'enc']], [['enc', 'mu'], ['enc', 'sg']], [['mu', 'z'], ['sg', 'z']], [['z', 'dec']], [['dec', 'loss']]];
    const BWD = [[['loss', 'dec']], [['dec', 'z']], [['z', 'mu'], ['z', 'sg']], [['mu', 'enc'], ['sg', 'enc']]];
    function stop() { cancelAnimationFrame(raf); raf = 0; }
    function play() {
      stop();
      if (reduced()) { s = 9; ss.set(s); draw(); return; }
      let t0 = 0;
      const f = now => {
        if (!cv.offsetParent) { s = 9; ss.set(s); stop(); return; }
        if (!t0) t0 = now;
        s = Math.min(9, (now - t0) / 650); ss.set(s); draw();
        raf = s < 9 ? requestAnimationFrame(f) : 0;
      };
      raf = requestAnimationFrame(f);
    }
    function draw() {
      if (!cv.offsetParent && cv.width) return;
      const { ctx: c, w, h } = G().fit(cv, 2.1);
      c.clearRect(0, 0, w, h);
      const P = k => [N[k][0] * w, N[k][1] * h];
      const blue = css('--p-blue'), orange = css('--p-orange'), ink = css('--ink'), rose = css('--p-rose');
      const blocked = mode === 'sample';
      const edges = [...FWD.flat(), ...(blocked ? [] : [['eps', 'z']])];
      c.lineWidth = 2; c.strokeStyle = css('--line');
      edges.forEach(([a, b]) => { const p = P(a), q = P(b); c.beginPath(); c.moveTo(p[0], p[1]); c.lineTo(q[0], q[1]); c.stroke(); });
      const seg = (a, b, u, col, off) => {
        const p = P(a), q = P(b), dx = q[0] - p[0], dy = q[1] - p[1], L2 = Math.hypot(dx, dy) || 1, ox = -dy / L2 * off, oy = dx / L2 * off;
        c.strokeStyle = col; c.lineWidth = 3.2;
        c.beginPath(); c.moveTo(p[0] + ox, p[1] + oy); c.lineTo(p[0] + ox + dx * u, p[1] + oy + dy * u); c.stroke();
        if (u > 0 && u < 1) { c.fillStyle = col; c.beginPath(); c.arc(p[0] + ox + dx * u, p[1] + oy + dy * u, 5, 0, 7); c.fill(); }
      };
      FWD.forEach((grp, k) => { const u = Math.min(1, Math.max(0, s - k)); if (u > 0) grp.forEach(([a, b]) => seg(a, b, u, blue, -3)); });
      if (!blocked) { const u = Math.min(1, Math.max(0, s - 1)); if (u > 0) seg('eps', 'z', u, blue, -3); }
      BWD.forEach((grp, k) => {
        if (blocked && k >= 2) return;
        const u = Math.min(1, Math.max(0, s - 5 - k)); if (u > 0) grp.forEach(([a, b]) => seg(a, b, u, orange, 3));
      });
      const fs = Math.max(11, Math.round(h * 0.06));
      c.font = `600 ${fs}px ` + css('--ui');
      const node = (k, col, wide) => {
        const [x, y] = P(k), bh = Math.max(30, h * 0.15);
        const bw = Math.max(wide ? 62 : 34, c.measureText(N[k][2]).width + 18);
        c.fillStyle = css('--surface'); c.strokeStyle = col; c.lineWidth = 2.2;
        rrect(c, x - bw / 2, y - bh / 2, bw, bh, 7); c.fill(); c.stroke();
        c.fillStyle = ink; c.font = `600 ${fs}px ` + css('--ui'); c.textAlign = 'center'; c.textBaseline = 'middle';
        c.fillText(N[k][2], x, y + 1); c.textBaseline = 'alphabetic';
      };
      node('x', css('--p-slate')); node('enc', blue, true); node('mu', blue); node('sg', blue);
      node('dec', css('--p-purple'), true); node('loss', rose, true);
      if (!blocked) node('eps', css('--p-gold'), true);
      const ztxt = blocked ? 'z ~ N(μ, σ²)' : 'z = μ + σ·ε';
      c.font = `600 ${fs}px ` + css('--ui');
      const [zx, zy] = P('z'), zb = Math.max(70, c.measureText(ztxt).width + 18), zh = Math.max(30, h * 0.15);
      c.fillStyle = css('--surface'); c.strokeStyle = blocked ? rose : orange; c.lineWidth = 2.4; c.setLineDash(blocked ? [5, 3] : []);
      rrect(c, zx - zb / 2, zy - zh / 2, zb, zh, 7); c.fill(); c.stroke(); c.setLineDash([]);
      c.fillStyle = ink; c.font = `600 ${fs}px ` + css('--ui'); c.textAlign = 'center'; c.textBaseline = 'middle';
      c.fillText(ztxt, zx, zy + 1); c.textBaseline = 'alphabetic';
      if (blocked && s >= 7) {
        c.strokeStyle = rose; c.lineWidth = 3.5; const r = 8, bx = zx + zb / 2 + 12, by = zy - zh / 2 - 4;
        c.beginPath(); c.moveTo(bx - r, by - r); c.lineTo(bx + r, by + r); c.moveTo(bx + r, by - r); c.lineTo(bx - r, by + r); c.stroke();
        c.fillStyle = rose; c.font = '600 12px ' + css('--ui'); c.fillText('gradient stops here', zx, zy + zh / 2 + 18);
      }
      c.fillStyle = css('--ink-2'); c.font = '500 11px ' + css('--ui'); c.textAlign = 'left';
      c.fillText(s < 5 ? 'forward pass: compute the loss' : 'backward pass: send the gradient back', 8, 14);
      const zv = MU + SG * eps;
      m[0].textContent = s >= 3 ? fmt(zv, 2) : '–';
      m[1].textContent = blocked ? '?' : '1';
      m[2].textContent = blocked ? '?' : 'ε = ' + fmt(eps, 2);
      say((blocked ? 's' : 'r') + (s < 7 ? '0' : '1'));
    }
    draw();
    seen = whenSeen(el, () => { if (!reduced()) { s = 0; play(); } });
    return { redraw: draw, onSlide: draw, destroy() { stop(); seen && seen.disconnect(); } };
  };

  /* ================= c12beta ================= */
  W.c12beta = function (el) {
    const L = W.c12blib, DD = data();
    const ui = shell(el, 'beta', 'Reconstruction against regularization', 'left: codes · right: samples from N(0, I)');
    if (!DD) { el.append(mk('div', 'c12b-err', 'The digit models did not load.')); return { redraw() {}, onSlide() {}, destroy() {} }; }
    const cv = canvas('Left: the latent codes of 400 held-out digits for the chosen model, with the prior circle. Right: a 7 by 7 grid of images decoded from points spread over the prior, from minus 2 to plus 2 in each latent number.');
    ui.vis.append(cv);
    let key = 'vae';
    const KEYS = [['ae', 'Autoencoder'], ['vae_b01', 'β = 0.1'], ['vae', 'β = 1'], ['vae_b2', 'β = 2'], ['vae_b4', 'β = 4']];
    segmented(ui, 'Model', KEYS, key, v => { key = v; draw(); });
    const m = metrics(ui, ['reconstruction', 'KL to prior', 'sum (β = 1)']);
    const MSG = {
      ae: '<b>No KL term.</b> Codes spread wherever they like, mostly far from N(0, I). Points from the prior decode to only a few kinds of digit (0s, 4s, 9s) and blends: most digits are never sampled.',
      vae_b01: '<b>Weak pull (β = 0.1).</b> The best reconstructions, but the codes spread out past the circle, so some prior samples land in gaps.',
      vae: '<b>Balanced (β = 1).</b> The codes fill the prior circle; almost every sample from N(0, I) decodes to a digit, and neighbors look alike.',
      vae_b2: '<b>Strong pull (β = 2).</b> Codes squeezed toward the origin; the grid shows fewer kinds of digits, and blurrier ones.',
      vae_b4: '<b>Posterior collapse (β = 4).</b> The KL term won: every code sits at 0, the KL is 0 and the latent carries no information. Every sample decodes to the same blur.'
    };
    const say = msgBox(ui, MSG);
    function draw() {
      if (!cv.offsetParent && cv.width) return;
      const { ctx: c, w, h } = G().fit(cv, 2.0);
      c.clearRect(0, 0, w, h);
      const S = Math.min(h - 8, w / 2 - 12), mdl = DD.models[key];
      const e = key === 'ae' ? L.extent(mdl.codes) : { cx: 0, cy: 0, half: 3.6 };
      drawCodes(c, mdl.codes, e, 4, 4, S, { fs: Math.max(8, Math.round(S / 32)) });
      const gx = w - S - 4, n = 7, cell = S / n;
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
        const z = [-2 + 4 * j / (n - 1), 2 - 4 * i / (n - 1)];
        drawDigit(c, L.decode(mdl, z), gx + j * cell + 1, 4 + i * cell + 1, cell - 2);
      }
      m[0].textContent = mdl.rec.toFixed(2);
      m[1].textContent = key === 'ae' ? '—' : mdl.kl.toFixed(2);
      m[2].textContent = key === 'ae' ? '—' : (mdl.rec + mdl.kl).toFixed(2);
      say(key);
    }
    draw();
    return { redraw: draw, onSlide: draw, destroy() {} };
  };
})();
