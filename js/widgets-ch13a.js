/* Chapter 13 simulations (section 13.1: vision transformers and CLIP).
   c13apatch  cut an image into patches: image side and patch size set the number of tokens and the attention cost
   c13aclip   CLIP's batch similarity matrix: training progress and temperature set the softmax rows, columns and loss
   c13azero   zero-shot classification in a 2-D cartoon of the shared space: move the image, choose the labels
   Contract: Widgets.NAME(el, ctx) -> { redraw(), onSlide?(), destroy?() }
   Pure logic lives in W.c13alib so it can be tested with node. All data are synthetic. */
(function () {
  'use strict';
  const root = typeof window !== 'undefined' ? window : globalThis;
  const W = (root.Widgets = root.Widgets || {});
  let uid = 0;

  /* ---------------- pure logic ---------------- */
  // Patches of a square side x side image with square p x p patches and C channels (null if p does not divide side).
  function patchInfo(side, p, C) {
    C = C || 3;
    if (side % p) return null;
    const g = side / p, n = g * g;
    return { g, n, tokens: n + 1, perPatch: p * p * C, pairs: (n + 1) * (n + 1) };
  }
  // softmax of each row (axis 1) or each column (axis 0) of M / tau
  function softmax(M, tau, axis) {
    const n = M.length, m = M[0].length, out = M.map(r => r.slice());
    if (axis === 1) {
      for (let i = 0; i < n; i++) {
        let mx = -Infinity; for (let j = 0; j < m; j++) mx = Math.max(mx, M[i][j] / tau);
        let s = 0; for (let j = 0; j < m; j++) { out[i][j] = Math.exp(M[i][j] / tau - mx); s += out[i][j]; }
        for (let j = 0; j < m; j++) out[i][j] /= s;
      }
    } else {
      for (let j = 0; j < m; j++) {
        let mx = -Infinity; for (let i = 0; i < n; i++) mx = Math.max(mx, M[i][j] / tau);
        let s = 0; for (let i = 0; i < n; i++) { out[i][j] = Math.exp(M[i][j] / tau - mx); s += out[i][j]; }
        for (let i = 0; i < n; i++) out[i][j] /= s;
      }
    }
    return out;
  }
  // CLIP's symmetric loss for a square similarity matrix S (matching pairs on the diagonal) at temperature tau
  function clipLoss(S, tau) {
    const R = softmax(S, tau, 1), Cm = softmax(S, tau, 0), n = S.length;
    let i2t = 0, t2i = 0;
    for (let i = 0; i < n; i++) { i2t -= Math.log(R[i][i]); t2i -= Math.log(Cm[i][i]); }
    i2t /= n; t2i /= n;
    return { R, C: Cm, i2t, t2i, total: (i2t + t2i) / 2 };
  }
  const lerpM = (A, B, a) => A.map((r, i) => r.map((v, j) => (1 - a) * v + a * B[i][j]));
  // zero-shot in 2-D: image direction and label directions given as angles in degrees
  function zeroShot(imgDeg, labelDegs, tau) {
    const cos = labelDegs.map(d => Math.cos((imgDeg - d) * Math.PI / 180));
    const z = cos.map(c => c / tau), mx = Math.max(...z), e = z.map(v => Math.exp(v - mx)), s = e.reduce((a, b) => a + b, 0);
    return { cos, p: e.map(v => v / s) };
  }
  // temperature slider: position 0..100 maps to tau = 0.01 .. 1 on a log scale
  const tauOf = pos => Math.pow(10, -2 + 2 * pos / 100);
  const posOf = tau => Math.round((Math.log10(tau) + 2) * 50);

  // The batch used by c13aclip; its first three rows and columns at the end of training are the worked example of the notes.
  const CLIP_IMG = ['dog', 'puppy', 'car', 'cup'];
  const CLIP_TXT = ['a dog on grass', 'a puppy on grass', 'a red car', 'a cup of coffee'];
  const S_START = [[0.05, 0.12, 0.08, 0.10], [0.11, 0.02, 0.09, 0.06], [0.07, 0.10, 0.04, 0.12], [0.09, 0.05, 0.11, 0.03]];
  const S_END = [[0.6, 0.5, 0.1, 0.0], [0.5, 0.7, 0.1, 0.1], [0.0, 0.1, 0.8, 0.2], [0.1, 0.0, 0.2, 0.7]];
  // The 2-D cartoon of c13azero (angles in degrees)
  const ZS_LABELS = [{ k: 'dog', d: 95, c: '--p-orange' }, { k: 'cat', d: 125, c: '--p-purple' }, { k: 'banana', d: 175, c: '--p-gold' },
    { k: 'apple', d: 220, c: '--p-green' }, { k: 'car', d: 330, c: '--p-blue' }];
  const ZS_PRESETS = [{ t: 'Dog photo', d: 100 }, { t: 'Dog or cat?', d: 110 }, { t: 'Apple photo', d: 226 }, { t: 'Apple with a note "car"', d: 290 }];

  W.c13alib = { patchInfo, softmax, clipLoss, lerpM, zeroShot, tauOf, posOf, S_START, S_END, ZS_LABELS, ZS_PRESETS };
  if (typeof document === 'undefined') return;

  const G = () => root.GD;
  const tok = n => G().css(n);
  const reduced = () => (G() && G().reducedMotion) ? G().reducedMotion() : false;
  const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const fmt = n => n.toLocaleString('en-US');
  function whenSeen(el, cb) {
    if (!('IntersectionObserver' in root)) { cb(); return { disconnect() {} }; }
    const io = new IntersectionObserver(es => { if (es.some(e => e.isIntersecting)) { io.disconnect(); cb(); } }, { threshold: 0.35 });
    io.observe(el);
    return io;
  }
  function mix(c1, c2, t) {   // blend two CSS colors, t in 0..1
    const a = G().rgb(c1), b = G().rgb(c2);
    return `rgb(${a.map((v, i) => Math.round(v + (b[i] - v) * t)).join(',')})`;
  }
  const themeWatch = new Set();
  if (G() && G().onTheme) G().onTheme(() => setTimeout(() => themeWatch.forEach(f => f()), 30));

  if (!document.getElementById('c13a-style')) {
    const st = document.createElement('style'); st.id = 'c13a-style';
    st.textContent = `
.c13a-seg { display: inline-flex; flex-wrap: wrap; border: 1px solid var(--line); border-radius: 8px; overflow: hidden; justify-self: start; }
.c13a-seg button { font: 600 .86em var(--ui); padding: .38em .62em; border: 0; border-right: 1px solid var(--line); background: var(--surface); color: var(--ink); cursor: pointer; }
.c13a-seg button:last-child { border-right: 0; }
.c13a-seg button.on { background: var(--p-blue); color: var(--surface); }
.c13a-seg button:disabled { color: var(--gray); background: var(--sunk); cursor: not-allowed; text-decoration: line-through; }
.c13a-row { display: grid; gap: .25em; font: 600 .82em var(--ui); }
.c13a-row > span { color: var(--ink-2); }
.c13a-sq { width: 100%; max-width: 18em; margin: 0 auto; }
.c13a-sq canvas { cursor: pointer; }
.c13a-msg { font: 400 .84em/1.45 var(--ui); background: var(--sunk); border-radius: 8px; padding: .5em .7em; min-height: 4.4em; }
.c13a-msg b { color: var(--ink); }
.c13a-bars { display: grid; gap: .3em; font: 600 .8em var(--ui); }
.c13a-bar { display: grid; grid-template-columns: 1.3em 4.2em minmax(0, 1fr) 7.6em; gap: .4em; align-items: center; }
.c13a-bar input { margin: 0; accent-color: var(--p-blue); }
.c13a-bar .tr { height: .95em; background: var(--sunk); border-radius: 4px; overflow: hidden; }
.c13a-bar .tr i { display: block; height: 100%; width: 0; background: var(--pc); border-radius: 4px; }
.c13a-bar .v { font: 600 .92em var(--mono); text-align: right; color: var(--ink-2); white-space: nowrap; }
.c13a-bar.off .tr, .c13a-bar.off label { opacity: .45; }
.c13a-bar label { color: var(--pc); font-weight: 700; }
.c13a-pre { display: flex; flex-wrap: wrap; gap: .35em; }
.c13a-pre .btn { font-size: .78em; padding: .35em .6em; }`;
    document.head.appendChild(st);
  }

  /* ====================================================================
     c13apatch: an image cut into patches
     ==================================================================== */
  W.c13apatch = function (el) {
    const id = 'c13apatch' + (++uid);
    const SIDES = [112, 224, 336, 448], PS = [8, 14, 16, 32];
    let side = 224, p = 16, sel = 0;
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Patches as tokens')}</b><span class="mini">click a patch to inspect it</span></div>
      <div class="bench-b">
        <div class="panel"><div class="c13a-sq"><canvas id="${id}-img" aria-label="A synthetic picture of a house, a tree and the sun, cut into a grid of square patches"></canvas></div></div>
        <div class="panel">
          <div class="c13a-row"><span>Image side (pixels)</span><div class="c13a-seg" data-g="side">${SIDES.map(s => `<button type="button" data-v="${s}">${s}</button>`).join('')}</div></div>
          <div class="c13a-row"><span>Patch size P (pixels)</span><div class="c13a-seg" data-g="p">${PS.map(s => `<button type="button" data-v="${s}">${s}</button>`).join('')}</div></div>
          <div class="metrics"><div><b data-m="tok">-</b><span>tokens (N + 1)</span></div><div><b data-m="per">-</b><span>numbers per patch</span></div><div><b data-m="pairs">-</b><span>attention scores</span></div></div>
          <canvas id="${id}-zoom" aria-label="The selected patch enlarged, and the start of the token sequence"></canvas>
          <div class="c13a-msg" data-m="msg"></div>
        </div>
      </div>`;
    const cv = el.querySelector('#' + id + '-img'), zc = el.querySelector('#' + id + '-zoom'), $ = s => el.querySelector(s);
    const scene = document.createElement('canvas');
    let sceneKey = '';
    function paintScene() {          // the picture, rendered at side x side pixels
      const key = side + '|' + tok('--p-blue-soft') + tok('--surface');
      if (key === sceneKey) return;
      sceneKey = key; scene.width = side; scene.height = side;
      const c = scene.getContext('2d'), s = side;
      const sky = c.createLinearGradient(0, 0, 0, s * 0.7);
      sky.addColorStop(0, tok('--p-blue-soft')); sky.addColorStop(1, mix(tok('--p-blue-soft'), tok('--surface'), 0.6));
      c.fillStyle = sky; c.fillRect(0, 0, s, s);
      c.fillStyle = tok('--p-gold'); c.beginPath(); c.arc(s * 0.8, s * 0.2, s * 0.09, 0, 2 * Math.PI); c.fill();
      c.fillStyle = mix(tok('--p-green'), tok('--surface'), 0.35);
      c.beginPath(); c.moveTo(0, s * 0.68); c.quadraticCurveTo(s * 0.3, s * 0.5, s * 0.62, s * 0.66); c.quadraticCurveTo(s * 0.85, s * 0.58, s, s * 0.64); c.lineTo(s, s); c.lineTo(0, s); c.fill();
      c.fillStyle = tok('--p-green'); c.fillRect(0, s * 0.8, s, s * 0.2);
      c.fillStyle = tok('--p-orange'); c.fillRect(s * 0.18, s * 0.5, s * 0.3, s * 0.26);           // house
      c.fillStyle = tok('--p-rose'); c.beginPath(); c.moveTo(s * 0.14, s * 0.51); c.lineTo(s * 0.33, s * 0.34); c.lineTo(s * 0.52, s * 0.51); c.fill();
      c.fillStyle = tok('--p-slate'); c.fillRect(s * 0.29, s * 0.62, s * 0.07, s * 0.14);
      c.fillStyle = tok('--p-blue'); c.fillRect(s * 0.21, s * 0.56, s * 0.06, s * 0.05); c.fillRect(s * 0.39, s * 0.56, s * 0.06, s * 0.05);
      c.fillStyle = tok('--p-slate'); c.fillRect(s * 0.7, s * 0.56, s * 0.04, s * 0.22);           // tree
      c.fillStyle = tok('--p-teal'); c.beginPath(); c.arc(s * 0.72, s * 0.5, s * 0.1, 0, 2 * Math.PI); c.fill();
    }
    const info = () => patchInfo(side, p);
    const defaultSel = I => Math.floor(0.6 * I.g) * I.g + Math.floor(0.33 * I.g);   // a patch on the house
    function metrics() {
      const I = info();
      $('[data-m=tok]').textContent = fmt(I.tokens);
      $('[data-m=per]').textContent = fmt(I.perPatch);
      $('[data-m=pairs]').textContent = fmt(I.pairs);
      const base = patchInfo(224, 16), r = I.pairs / base.pairs;
      const rs = r >= 10 ? r.toFixed(0) : r >= 1 ? r.toFixed(1) : r.toFixed(2);
      $('[data-m=msg]').innerHTML = `<b>${I.g} × ${I.g} = ${fmt(I.n)} patches</b>, plus one class token. Every token attends to every token: (N + 1)² = ${fmt(I.pairs)} scores per head and layer, <b>${rs}×</b> the cost of a 224-pixel image with 16-pixel patches.`;
    }
    function draw() {
      if (!cv.offsetParent) return;
      paintScene();
      const { ctx, w, h } = G().fit(cv, 1);
      const I = info(), cs = w / I.g;
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(scene, 0, 0, w, h);
      ctx.strokeStyle = tok('--surface'); ctx.globalAlpha = I.g > 30 ? 0.55 : 0.85; ctx.lineWidth = I.g > 30 ? 0.6 : 1.2;
      ctx.beginPath();
      for (let k = 1; k < I.g; k++) { ctx.moveTo(k * cs, 0); ctx.lineTo(k * cs, h); ctx.moveTo(0, k * cs); ctx.lineTo(w, k * cs); }
      ctx.stroke(); ctx.globalAlpha = 1;
      const r = Math.floor(sel / I.g), c = sel % I.g;
      ctx.strokeStyle = tok('--maroon-ink'); ctx.lineWidth = 3;
      ctx.strokeRect(c * cs + 1.5, r * cs + 1.5, Math.max(2, cs - 3), Math.max(2, cs - 3));
      drawZoom(I);
    }
    function drawZoom(I) {
      if (!zc.offsetParent) return;
      const { ctx, w, h } = G().fit(zc, 3.1);
      ctx.clearRect(0, 0, w, h);
      const font = tok('--ui'), ink = tok('--ink'), ink2 = tok('--ink-2');
      const fs = Math.max(11, Math.round(w / 34));
      const r = Math.floor(sel / I.g), c = sel % I.g, zs = h - fs - 10;
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(scene, c * p, r * p, p, p, 0, 2, zs, zs);
      ctx.strokeStyle = tok('--maroon-ink'); ctx.lineWidth = 2; ctx.strokeRect(1, 3, zs - 2, zs - 2);
      if (p <= 16) {   // the pixel grid of the patch
        ctx.strokeStyle = tok('--surface'); ctx.globalAlpha = 0.45; ctx.lineWidth = 0.6; ctx.beginPath();
        for (let k = 1; k < p; k++) { const q = k * zs / p; ctx.moveTo(q, 2); ctx.lineTo(q, 2 + zs); ctx.moveTo(0, 2 + q); ctx.lineTo(zs, 2 + q); }
        ctx.stroke(); ctx.globalAlpha = 1;
      }
      ctx.fillStyle = ink2; ctx.font = `600 ${fs}px ${font}`; ctx.textBaseline = 'alphabetic';
      ctx.fillText(`patch ${fmt(sel + 1)} of ${fmt(I.n)}`, 0, h - 4);
      // the token sequence: class token, then patches in reading order
      const x0 = zs + 16, avail = w - x0, k = Math.max(3, Math.min(9, Math.floor((avail - 30) / (fs * 2.4)))), bw = (avail - 26) / (k + 1);
      ctx.fillStyle = ink; ctx.font = `700 ${fs}px ${font}`;
      ctx.fillText(`${p} × ${p} × 3 = ${fmt(I.perPatch)} numbers per token`, x0, fs + 2);
      ctx.fillStyle = ink2; ctx.font = `600 ${fs}px ${font}`;
      ctx.fillText('the sequence the transformer reads:', x0, 2 * fs + 10);
      const y = 2 * fs + 20, bh = Math.max(8, Math.min(bw * 0.9, h - y - 6));
      for (let t = 0; t <= k; t++) {
        const x = x0 + t * bw;
        if (t === 0) {
          ctx.fillStyle = tok('--p-purple-soft'); ctx.fillRect(x, y, bw - 4, bh);
          ctx.strokeStyle = tok('--p-purple'); ctx.lineWidth = 1.5; ctx.strokeRect(x, y, bw - 4, bh);
          ctx.fillStyle = tok('--p-purple'); ctx.font = `700 ${Math.round(fs * 0.85)}px ${font}`; ctx.textAlign = 'center';
          ctx.fillText('CLS', x + (bw - 4) / 2, y + bh / 2 + fs * 0.3); ctx.textAlign = 'left';
        } else {
          const q = t - 1, qr = Math.floor(q / I.g), qc = q % I.g;
          ctx.drawImage(scene, qc * p, qr * p, p, p, x, y, bw - 4, bh);
          ctx.strokeStyle = tok('--line'); ctx.lineWidth = 1; ctx.strokeRect(x, y, bw - 4, bh);
        }
      }
      ctx.fillStyle = ink2; ctx.font = `700 ${fs}px ${font}`; ctx.fillText('…', x0 + (k + 1) * bw - 2, y + bh / 2 + 4);
    }
    function setBtns() {
      el.querySelectorAll('[data-g=side] button').forEach(b => { const v = +b.dataset.v; b.classList.toggle('on', v === side); b.disabled = v !== side && !patchInfo(v, p); b.title = b.disabled ? `${v} is not a multiple of ${p}` : ''; });
      el.querySelectorAll('[data-g=p] button').forEach(b => { const v = +b.dataset.v; b.classList.toggle('on', v === p); b.disabled = v !== p && !patchInfo(side, v); b.title = b.disabled ? `${side} is not a multiple of ${v}` : ''; });
    }
    function update() { setBtns(); metrics(); draw(); }
    el.querySelectorAll('[data-g] button').forEach(b => b.addEventListener('click', () => {
      const v = +b.dataset.v;
      if (b.parentNode.dataset.g === 'side') side = v; else p = v;
      sel = defaultSel(info());
      update();
    }));
    cv.addEventListener('click', e => {
      const rc = cv.getBoundingClientRect(), I = info();
      const c = Math.min(I.g - 1, Math.floor((e.clientX - rc.left) / rc.width * I.g)), r = Math.min(I.g - 1, Math.floor((e.clientY - rc.top) / rc.height * I.g));
      sel = r * I.g + c; draw();
    });
    const onTheme = () => { sceneKey = ''; draw(); };
    themeWatch.add(onTheme);
    sel = defaultSel(info());
    update();
    return { redraw: draw, onSlide() { draw(); }, destroy() { themeWatch.delete(onTheme); } };
  };

  /* ====================================================================
     c13aclip: the batch similarity matrix and CLIP's loss
     ==================================================================== */
  W.c13aclip = function (el) {
    const id = 'c13aclip' + (++uid), n = CLIP_IMG.length;
    let a = 1, tau = tauOf(posOf(0.1)), view = 'row', raf = 0, seen = null;
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'The contrastive matrix')}</b><span class="mini">a batch of 4 image and caption pairs; matches on the diagonal</span></div>
      <div class="bench-b">
        <div class="panel"><canvas id="${id}-m" aria-label="A 4 by 4 matrix of similarities between four images and four captions"></canvas></div>
        <div class="panel">
          <div class="c13a-row"><span>Show</span><div class="c13a-seg" data-g="view"><button type="button" data-v="cos">cosine s</button><button type="button" data-v="row">image → text</button><button type="button" data-v="col">text → image</button></div></div>
          <div class="ctl"><div class="r"><label for="${id}-a">Training progress</label><output id="${id}-ao"></output></div>
            <input type="range" id="${id}-a" min="0" max="100" step="1" value="100"></div>
          <div class="ctl"><div class="r"><label for="${id}-t">Temperature τ</label><output id="${id}-to"></output></div>
            <input type="range" id="${id}-t" min="0" max="100" step="1" value="${posOf(0.1)}"></div>
          <div class="btns"><button class="btn primary" type="button" data-a="play">Train from the start</button></div>
          <div class="metrics"><div><b data-m="i2t">-</b><span>loss image → text</span></div><div><b data-m="t2i">-</b><span>loss text → image</span></div><div><b data-m="tot">-</b><span>CLIP loss</span></div></div>
          <div class="c13a-msg" data-m="msg"></div>
        </div>
      </div>`;
    const cv = el.querySelector('#' + id + '-m'), $ = s => el.querySelector(s);
    const S = () => lerpM(S_START, S_END, a);
    function update() {
      const L = clipLoss(S(), tau);
      $('#' + id + '-ao').textContent = Math.round(a * 100) + ' %';
      $('#' + id + '-to').textContent = tau.toFixed(tau < 0.1 ? 3 : 2) + ' (scale ' + (1 / tau).toFixed(1) + ')';
      $('[data-m=i2t]').textContent = L.i2t.toFixed(3);
      $('[data-m=t2i]').textContent = L.t2i.toFixed(3);
      $('[data-m=tot]').textContent = L.total.toFixed(3);
      const msg = view === 'cos'
        ? 'Cosine similarity of each image (row) with each caption (column). Training pushes the diagonal up and the rest down.'
        : view === 'row'
          ? 'Each <b>row</b> is a softmax over the 4 captions: which caption belongs to this image? The loss is −ln of the diagonal entry, averaged over rows.'
          : 'Each <b>column</b> is a softmax over the 4 images: which image belongs to this caption? CLIP averages both directions.';
      $('[data-m=msg]').innerHTML = msg + ' Guessing at random gives ln 4 = 1.386.';
      draw();
    }
    function draw() {
      if (!cv.offsetParent) return;
      const { ctx, w, h } = G().fit(cv, 1.55);
      ctx.clearRect(0, 0, w, h);
      const font = tok('--ui'), ink = tok('--ink'), ink2 = tok('--ink-2'), surf = tok('--surface');
      const M = S(), L = clipLoss(M, tau), V = view === 'cos' ? M : view === 'row' ? L.R : L.C;
      const fs = Math.max(10, Math.round(w / 36)), left = Math.round(w * 0.2), top = Math.round(h * 0.2);
      const cw = (w - left - 4) / n, ch = (h - top - 4) / n;
      const imgCols = ['--p-orange', '--p-rose', '--p-blue', '--p-teal'];
      ctx.textAlign = 'center';
      CLIP_TXT.forEach((t, j) => {      // column heads: T_j and the caption on two lines
        const words = t.split(' '), half = Math.ceil(words.length / 2), x = left + (j + 0.5) * cw;
        ctx.fillStyle = tok('--p-purple'); ctx.font = `700 ${fs}px ${font}`; ctx.fillText('T' + (j + 1), x, top - 2.4 * fs - 4);
        ctx.fillStyle = ink2; ctx.font = `600 ${fs}px ${font}`;
        ctx.fillText(words.slice(0, half).join(' '), x, top - 1.3 * fs - 2);
        ctx.fillText(words.slice(half).join(' '), x, top - 0.3 * fs - 2);
      });
      ctx.textAlign = 'left';
      CLIP_IMG.forEach((t, i) => {      // row heads: I_i and the image name with a colored swatch
        const y = top + (i + 0.5) * ch;
        ctx.fillStyle = tok(imgCols[i]); ctx.fillRect(2, y - fs, fs * 1.6, fs * 1.6);
        ctx.fillStyle = tok('--p-green'); ctx.font = `700 ${fs}px ${font}`; ctx.fillText('I' + (i + 1), fs * 2 + 4, y - 2);
        ctx.fillStyle = ink2; ctx.font = `600 ${fs}px ${font}`; ctx.fillText(t, fs * 2 + 4, y + fs);
      });
      const hi = tok('--p-blue'), lo = tok('--sunk');
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
        const x = left + j * cw, y = top + i * ch, v = V[i][j];
        const t = view === 'cos' ? Math.max(0, Math.min(1, v / 0.8)) : v;
        ctx.fillStyle = mix(lo, hi, t); ctx.fillRect(x + 1.5, y + 1.5, cw - 3, ch - 3);
        if (i === j) { ctx.strokeStyle = tok('--maroon-ink'); ctx.lineWidth = 2.5; ctx.strokeRect(x + 2.5, y + 2.5, cw - 5, ch - 5); }
        ctx.fillStyle = t > 0.55 ? surf : ink; ctx.font = `700 ${Math.round(fs * 1.12)}px ${tok('--mono')}`; ctx.textAlign = 'center';
        ctx.fillText(view === 'cos' ? v.toFixed(2) : v.toFixed(3), x + cw / 2, y + ch / 2 + fs * 0.4);
      }
      ctx.textAlign = 'left';
    }
    function stop() { cancelAnimationFrame(raf); raf = 0; }
    function finish() { stop(); a = 1; $('#' + id + '-a').value = 100; update(); }
    function play() {
      stop();
      if (reduced()) { finish(); return; }
      a = 0; let last = 0;
      const step = ts => {
        if (!cv.offsetParent) { finish(); return; }
        if (!last) last = ts;
        a = Math.min(1, a + (ts - last) / 3500); last = ts;
        $('#' + id + '-a').value = Math.round(a * 100); update();
        if (a < 1) raf = requestAnimationFrame(step); else raf = 0;
      };
      raf = requestAnimationFrame(step);
    }
    $('#' + id + '-a').addEventListener('input', e => { stop(); a = +e.target.value / 100; update(); });
    $('#' + id + '-t').addEventListener('input', e => { tau = tauOf(+e.target.value); update(); });
    el.querySelectorAll('[data-g=view] button').forEach(b => b.addEventListener('click', () => {
      view = b.dataset.v; el.querySelectorAll('[data-g=view] button').forEach(x => x.classList.toggle('on', x === b)); update();
    }));
    el.querySelector('[data-g=view] [data-v=row]').classList.add('on');
    $('[data-a=play]').onclick = play;
    themeWatch.add(draw);
    update();
    seen = whenSeen(el, () => { if (!reduced()) play(); });
    return { redraw: draw, onSlide() { draw(); }, destroy() { stop(); seen && seen.disconnect(); themeWatch.delete(draw); } };
  };

  /* ====================================================================
     c13azero: zero-shot classification in a 2-D cartoon of the shared space
     ==================================================================== */
  W.c13azero = function (el) {
    const id = 'c13azero' + (++uid);
    let img = ZS_PRESETS[0].d, tau = tauOf(posOf(0.1)), dragging = false;
    const on = ZS_LABELS.map(L => L.k !== 'banana');
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Zero-shot classification')}</b><span class="mini">drag the image arrow around the circle</span></div>
      <div class="bench-b">
        <div class="panel"><div class="c13a-sq"><canvas id="${id}-c" style="touch-action:none" aria-label="A circle with one arrow per label prompt and a draggable arrow for the image"></canvas></div></div>
        <div class="panel">
          <div class="c13a-pre">${ZS_PRESETS.map((P, i) => `<button type="button" class="btn" data-pre="${i}">${esc(P.t)}</button>`).join('')}</div>
          <div class="mini">Labels: tick one to add "a photo of a …" to the classifier</div>
          <div class="c13a-bars">${ZS_LABELS.map((L, i) => `<div class="c13a-bar p-${L.c.slice(4)}" data-i="${i}"><input type="checkbox" id="${id}-l${i}" ${on[i] ? 'checked' : ''}><label for="${id}-l${i}">${L.k}</label><div class="tr"><i></i></div><span class="v"></span></div>`).join('')}</div>
          <div class="ctl"><div class="r"><label for="${id}-t">Temperature τ</label><output id="${id}-to"></output></div>
            <input type="range" id="${id}-t" min="0" max="100" step="1" value="${posOf(0.1)}"></div>
          <div class="c13a-msg" data-m="msg"></div>
        </div>
      </div>`;
    const cv = el.querySelector('#' + id + '-c'), $ = s => el.querySelector(s);
    function result() {
      const act = ZS_LABELS.map((L, i) => i).filter(i => on[i]);
      return { act, R: zeroShot(img, act.map(i => ZS_LABELS[i].d), tau) };
    }
    function update() {
      const { act, R } = result();
      $('#' + id + '-to').textContent = tau.toFixed(tau < 0.1 ? 3 : 2);
      let best = -1, bp = -1;
      ZS_LABELS.forEach((L, i) => {
        const row = el.querySelector(`.c13a-bar[data-i="${i}"]`), k = act.indexOf(i);
        row.classList.toggle('off', k < 0);
        const cos = Math.cos((img - L.d) * Math.PI / 180);
        row.querySelector('i').style.width = k < 0 ? '0' : (100 * R.p[k]).toFixed(1) + '%';
        row.querySelector('.v').textContent = k < 0 ? `cos ${cos.toFixed(2)}` : `${(100 * R.p[k]).toFixed(1)} % · ${cos.toFixed(2)}`;
        if (k >= 0 && R.p[k] > bp) { bp = R.p[k]; best = i; }
      });
      $('[data-m=msg]').innerHTML = act.length < 2
        ? 'Tick at least two labels: a classifier needs something to choose between.'
        : `Prediction: <b>"a photo of a ${ZS_LABELS[best].k}"</b>, ${(100 * bp).toFixed(1)} %. Adding a label only adds one text embedding: no retraining.`;
      draw();
    }
    function draw() {
      if (!cv.offsetParent) return;
      const { ctx, w, h } = G().fit(cv, 1);
      ctx.clearRect(0, 0, w, h);
      const cx = w / 2, cy = h / 2, R = w * 0.33, font = tok('--ui'), fs = Math.max(11, Math.round(w / 24));
      ctx.strokeStyle = tok('--line'); ctx.lineWidth = 1.5; ctx.beginPath(); ctx.arc(cx, cy, R, 0, 2 * Math.PI); ctx.stroke();
      const pt = (d, r) => [cx + r * Math.cos(d * Math.PI / 180), cy - r * Math.sin(d * Math.PI / 180)];
      const arrow = (d, col, lw, dash) => {
        const [x, y] = pt(d, R);
        ctx.strokeStyle = col; ctx.fillStyle = col; ctx.lineWidth = lw; ctx.setLineDash(dash || []);
        ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(x, y); ctx.stroke(); ctx.setLineDash([]);
        const a = Math.atan2(y - cy, x - cx), hl = 6 + lw * 2;
        ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x - hl * Math.cos(a - 0.4), y - hl * Math.sin(a - 0.4)); ctx.lineTo(x - hl * Math.cos(a + 0.4), y - hl * Math.sin(a + 0.4)); ctx.fill();
      };
      ZS_LABELS.forEach((L, i) => {
        ctx.globalAlpha = on[i] ? 1 : 0.25;
        arrow(L.d, tok(L.c), 2, [5, 4]);
        const [lx, ly] = pt(L.d, R + fs * 1.4);
        ctx.fillStyle = tok(L.c); ctx.font = `700 ${fs}px ${font}`; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
        ctx.fillText(L.k, lx, ly);
        ctx.globalAlpha = 1;
      });
      const { act, R: Z } = result();
      if (act.length > 1) {          // the angle to the winning label
        let k = 0; Z.p.forEach((v, j) => { if (v > Z.p[k]) k = j; });
        const diff = ((ZS_LABELS[act[k]].d - img) % 360 + 540) % 360 - 180;
        ctx.strokeStyle = tok('--maroon-ink'); ctx.lineWidth = 2.2; ctx.beginPath();
        ctx.arc(cx, cy, R * 0.3, -img * Math.PI / 180, -(img + diff) * Math.PI / 180, diff > 0); ctx.stroke();
      }
      arrow(img, tok('--ink'), 3.5);
      const [hx, hy] = pt(img, R);
      ctx.fillStyle = tok('--surface'); ctx.strokeStyle = tok('--ink'); ctx.lineWidth = 2.5;
      ctx.beginPath(); ctx.arc(hx, hy, 8, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
      ctx.font = `700 ${Math.round(fs * 0.9)}px ${font}`; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
      const [ix, iy] = pt(img, R * 0.62), tw = ctx.measureText('image').width;
      ctx.fillStyle = tok('--surface'); ctx.fillRect(ix - tw / 2 - 3, iy - fs * 0.6, tw + 6, fs * 1.2);
      ctx.fillStyle = tok('--ink'); ctx.fillText('image', ix, iy);
      ctx.textAlign = 'left'; ctx.textBaseline = 'alphabetic';
    }
    function angleAt(e) {
      const r = cv.getBoundingClientRect(), x = e.clientX - r.left - r.width / 2, y = r.height / 2 - (e.clientY - r.top);
      return ((Math.atan2(y, x) * 180 / Math.PI) + 360) % 360;
    }
    cv.addEventListener('pointerdown', e => { dragging = true; cv.setPointerCapture(e.pointerId); img = angleAt(e); update(); });
    cv.addEventListener('pointermove', e => { if (dragging) { img = angleAt(e); update(); } });
    const end = () => { dragging = false; };
    cv.addEventListener('pointerup', end); cv.addEventListener('pointercancel', end);
    el.querySelectorAll('[data-pre]').forEach(b => b.addEventListener('click', () => { img = ZS_PRESETS[+b.dataset.pre].d; update(); }));
    ZS_LABELS.forEach((L, i) => $('#' + id + '-l' + i).addEventListener('change', e => { on[i] = e.target.checked; update(); }));
    $('#' + id + '-t').addEventListener('input', e => { tau = tauOf(+e.target.value); update(); });
    themeWatch.add(draw);
    update();
    return { redraw: draw, onSlide() { draw(); }, destroy() { themeWatch.delete(draw); } };
  };
})();
