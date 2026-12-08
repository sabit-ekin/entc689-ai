/* Chapter 9 simulations (section 9.8, self-supervised and contrastive learning).
   c9sslpipe   Explainer: the SimCLR pipeline, one stage at a time (image, two augmentations, encoder, projection, loss)
   c9sslembed  Playground: views on a circle trained with real NT-Xent (InfoNCE) gradient steps; temperature, batch size,
               and what happens without negatives
   Contract: Widgets.NAME(el, ctx) -> { redraw(), onSlide?(), destroy?() }
   Pure logic lives in W.c9ssllib so it can be tested with node. The worked example and the Python cells of Section 9.8
   use the same loss: views 2k and 2k+1 are the two views of image k. */
(function () {
  'use strict';
  const root = typeof window !== 'undefined' ? window : globalThis;
  const W = (root.Widgets = root.Widgets || {});

  /* ---------------- seeded random numbers ---------------- */
  function rng(seed) {
    let a = seed >>> 0;
    const u = () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    return { u };
  }

  /* ---------------- NT-Xent (the InfoNCE loss of SimCLR) ----------------
     Z: 2N vectors of length 1; the partner of view i is i ^ 1 (views 0,1 come from image 0, views 2,3 from image 1, ...).
     loss = mean over the 2N views of  -log( exp(s_ip / tau) / sum_{k != i} exp(s_ik / tau) ),  s = dot products.
     neg = false keeps only the pull term  -s_ip / tau  (no negatives in the loss).
     Returns { L, P (softmax rows, P[i][i] = 0), S (similarities), G (gradient dL/dz_i) }.
     Gradient: dL/dz_i = ( sum_k (P_ik + P_ki) z_k  -  2 z_p(i) ) / (2N tau). */
  function ntxent(Z, tau, neg = true) {
    const M = Z.length, d = Z[0].length;
    const S = Z.map(a => Z.map(b => a.reduce((s, v, k) => s + v * b[k], 0)));
    const P = [], G = Z.map(() => new Array(d).fill(0));
    let L = 0;
    for (let i = 0; i < M; i++) {
      const p = i ^ 1, row = new Array(M).fill(0);
      let mx = -Infinity, den = 0;
      for (let k = 0; k < M; k++) if (k !== i) mx = Math.max(mx, S[i][k] / tau);
      for (let k = 0; k < M; k++) if (k !== i) { row[k] = Math.exp(S[i][k] / tau - mx); den += row[k]; }
      for (let k = 0; k < M; k++) row[k] /= den;
      P.push(row);
      L += neg ? -(S[i][p] / tau - mx - Math.log(den)) : -S[i][p] / tau;
    }
    L /= M;
    for (let i = 0; i < M; i++) {
      const p = i ^ 1;
      for (let k = 0; k < M; k++) {
        const c = (neg ? P[i][k] + P[k][i] : 0) - (k === p ? 2 : 0);
        if (c) for (let t = 0; t < d; t++) G[i][t] += c * Z[k][t] / (M * tau);
      }
    }
    return { L, P, S, G };
  }
  const unit = th => th.map(a => [Math.cos(a), Math.sin(a)]);
  // One gradient step on the angles of 2N points on the unit circle. The step of each point is capped at 0.12 rad so a
  // small temperature (large gradients) stays stable; the step size is otherwise the same for every temperature.
  const LR = 0.02, CAP = 0.12;
  function circleStep(th, tau, neg = true) {
    const r = ntxent(unit(th), tau, neg), M = th.length;
    return th.map((a, i) => {
      const g = -Math.sin(a) * r.G[i][0] + Math.cos(a) * r.G[i][1];
      return a - Math.max(-CAP, Math.min(CAP, LR * M * g));
    });
  }
  // Share of views whose nearest other view is their own partner.
  function pairAcc(th) {
    const M = th.length; let ok = 0;
    for (let i = 0; i < M; i++) {
      let best = -1, bs = -Infinity;
      for (let k = 0; k < M; k++) if (k !== i) { const s = Math.cos(th[i] - th[k]); if (s > bs) { bs = s; best = k; } }
      if (best === (i ^ 1)) ok++;
    }
    return ok / M;
  }
  // Crowding: length of the mean vector, 1 when every point sits in one spot, 0 when they are spread evenly.
  function crowding(th) { let c = 0, s = 0; th.forEach(a => { c += Math.cos(a); s += Math.sin(a); }); return Math.hypot(c, s) / th.length; }
  // An untrained encoder: every view lands in a narrow arc around the top of the circle, in random order.
  function start(n, seed) { const r = rng(seed); return Array.from({ length: 2 * n }, () => Math.PI / 2 + (r.u() - 0.5) * Math.PI * 0.6); }
  function train(th, tau, neg, steps) { let t = th; for (let s = 0; s < steps; s++) t = circleStep(t, tau, neg); return t; }

  // The fixed batch of the pipeline explainer: three images, two views each, embedded at these angles (degrees).
  const PIPE_DEG = [30, 60, 90, 140, 230, 270];

  W.c9ssllib = { rng, ntxent, unit, circleStep, pairAcc, crowding, start, train, PIPE_DEG, LR, CAP };
  if (typeof document === 'undefined') { if (typeof module !== 'undefined') module.exports = W.c9ssllib; return; }

  /* ---------------- shared DOM helpers ---------------- */
  let uid = 0;
  const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const reduced = () => (root.GD && root.GD.reducedMotion) ? root.GD.reducedMotion() : false;
  const PAL = ['blue', 'orange', 'teal', 'rose', 'gold', 'purple', 'green', 'slate'];

  if (!document.getElementById('c9ssl-style')) {
    const st = document.createElement('style'); st.id = 'c9ssl-style';
    st.textContent = `
.c9ssl-svg { width: 100%; display: block; }
html.slides .c9ssl-svg { max-height: 15em; }
.c9ssl-svg .pf { fill: var(--ps); stroke: var(--pc); stroke-width: 1.6; }
.c9ssl-svg .ps { stroke: var(--pc); fill: none; stroke-width: 2.4; }
.c9ssl-svg .pd { fill: var(--pc); stroke: none; }
.c9ssl-svg text { font: 500 12.5px var(--ui); fill: var(--ink); }
.c9ssl-svg text.sm { font-size: 11px; fill: var(--ink-2); }
.c9ssl-svg text.b { font-weight: 700; }
.c9ssl-svg .ax { stroke: var(--line); stroke-width: 1; fill: none; }
.c9ssl-svg .arr { stroke: var(--ink-2); stroke-width: 1.6; fill: none; }
.c9ssl-svg .stage { transition: opacity .35s; }
.c9ssl-svg .stage.off { opacity: .14; }
.c9ssl-svg .stage.on .hl { stroke: var(--p-blue) !important; stroke-width: 2.6 !important; }
.c9ssl-msg { font: 400 .84em/1.45 var(--ui); color: var(--ink); background: var(--sunk); border-radius: 8px; padding: .45em .65em; height: 5.2em; overflow: auto; }
html.slides .c9ssl-msg { height: 4.7em; font-size: .8em; }
.c9ssl-msg b { color: var(--p-blue); }
.c9ssl-pills { display: flex; flex-wrap: wrap; gap: .3em; margin: .1em 0 .4em; }
.c9ssl-pills span { font: 700 .7em var(--ui); padding: .28em .6em; border-radius: 999px; border: 1.5px solid var(--line); color: var(--ink-2); }
.c9ssl-pills span.done { border-color: var(--p-blue); color: var(--p-blue); }
.c9ssl-pills span.on { background: var(--p-blue); border-color: var(--p-blue); color: var(--surface); }
.c9ssl-pad { padding: .5em .8em .8em; }
.c9ssl-step { font: 600 .76em var(--mono); color: var(--ink-2); }`;
    document.head.appendChild(st);
  }

  /* ====================================================================
     c9sslpipe: the SimCLR pipeline, stage by stage
     ==================================================================== */
  // A small picture (sky, sun, hill, tree) drawn in a 70 x 70 box. Colors come from palette tokens so a "color
  // distortion" is a different set of tokens and "grayscale" is the slate token everywhere.
  function picture(cols, flip) {
    const [sky, sun, hill, tree] = cols;
    const g = `<rect x="0" y="0" width="70" height="70" style="fill:var(--p-${sky}-soft)"/>` +
      `<circle cx="52" cy="17" r="9" style="fill:var(--p-${sun})"/>` +
      `<path d="M0,52 Q22,34 44,48 T70,44 V70 H0 Z" style="fill:var(--p-${hill})"/>` +
      `<rect x="17" y="34" width="4" height="14" style="fill:var(--ink-2)"/><circle cx="19" cy="31" r="9" style="fill:var(--p-${tree})"/>`;
    return flip ? `<g transform="translate(70,0) scale(-1,1)">${g}</g>` : g;
  }
  W.c9sslpipe = function (el) {
    const L = W.c9ssllib, k = ++uid, cid = 'c9ssl-c' + k, fid = 'c9ssl-f' + k, mid = 'c9ssl-m' + k;
    // similarities of the six views of the fixed batch, and the loss of view 0 at tau = 0.2
    const Z = L.unit(L.PIPE_DEG.map(d => d * Math.PI / 180)), R = L.ntxent(Z, 0.2);
    const p01 = R.P[0][1];
    const STEPS = [
      { t: '1 Image', cap: '<b>One unlabeled image.</b> No label, no caption: just pixels. The task will be made from the image itself.' },
      { t: '2 Two views', cap: '<b>Two random augmentations.</b> One view is cropped, enlarged and recolored; the other is flipped, gray and blurred. Both still show the same scene, so they form a <b>positive pair</b>.' },
      { t: '3 Encoder f', cap: '<b>The same encoder f</b> (for example a ResNet-50, shared weights) turns each view into a representation h, a vector of 2,048 numbers for that network.' },
      { t: '4 Head g', cap: '<b>A small projection head g</b>, a multilayer perceptron (MLP) with one hidden layer, maps h to a shorter vector z, scaled to length 1. The loss is computed on z.' },
      { t: '5 Pull', cap: `<b>Pull the pair together.</b> The cosine similarity of z and z′ should be high. Here it is ${R.S[0][1].toFixed(2)}.` },
      { t: '6 Push', cap: `<b>Push every other view away.</b> A batch of N = 3 images gives 2N = 6 views. Each row of the matrix is one softmax over the 5 other views; the partner should win. Row 1 gives it ${(p01 * 100).toFixed(0)} % at τ = 0.2.` },
      { t: '7 Keep f', cap: '<b>After training, keep f and throw g away.</b> The representation h is what you reuse: for a linear probe, k-nearest neighbors or fine-tuning on a small labeled set.' }
    ];
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'The SimCLR pipeline')}</b><span class="mini">one positive pair, then the whole batch</span></div>
      <svg class="c9ssl-svg" viewBox="0 0 720 270" role="img" aria-label="SimCLR: an image, two augmented views, a shared encoder f giving h, a projection head g giving z, and a contrastive loss over a batch of six views"></svg>
      <div class="c9ssl-pad">
        <div class="c9ssl-pills">${STEPS.map((s, i) => `<span data-s="${i}">${s.t}</span>`).join('')}</div>
        <div class="c9ssl-msg" aria-live="polite"></div>
        <div class="btns" style="margin-top:.5em"><button class="btn" data-a="back">Back</button><button class="btn" data-a="next">Next</button><button class="btn primary" data-a="play">Play</button></div>
      </div>`;
    const $ = s => el.querySelector(s), svg = $('svg');
    const arrow = (x1, y1, x2, y2) => `<line class="arr" x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" marker-end="url(#${mid})"/>`;
    const trap = (x, y, w, h, c, lab, sub) => `<path class="pf hl" d="M${x},${y} L${x + w},${y + h * 0.18} L${x + w},${y + h * 0.82} L${x},${y + h} Z" style="fill:var(--p-${c}-soft);stroke:var(--p-${c});stroke-width:1.5"/>` +
      `<text class="b" x="${x + w / 2}" y="${y + h / 2 + 2}" text-anchor="middle" style="fill:var(--p-${c})">${lab}</text><text class="sm" x="${x + w / 2}" y="${y + h / 2 + 18}" text-anchor="middle">${sub}</text>`;
    const vec = (x, y, n, c, lab) => { let s = ''; for (let i = 0; i < n; i++) s += `<rect x="${x}" y="${y + i * 9}" width="14" height="8" rx="1.5" style="fill:var(--p-${c});opacity:${0.35 + 0.65 * ((i * 37) % 10) / 10}"/>`; return s + `<text class="b" x="${x + 7}" y="${y - 6}" text-anchor="middle">${lab}</text>`; };
    // matrix of the batch (right side)
    function matrix() {
      const x0 = 556, y0 = 70, c = 22;
      let s = `<text class="b" x="${x0 + 3 * c}" y="${y0 - 26}" text-anchor="middle">batch of 6 views</text><text class="sm" x="${x0 + 3 * c}" y="${y0 - 10}" text-anchor="middle">softmax of each row, τ = 0.2</text>`;
      for (let i = 0; i < 6; i++) for (let j = 0; j < 6; j++) {
        const x = x0 + j * c, y = y0 + i * c, pos = j === (i ^ 1);
        if (i === j) { s += `<rect x="${x}" y="${y}" width="${c - 2}" height="${c - 2}" rx="3" style="fill:var(--surface);stroke:var(--line)"/><path d="M${x + 4},${y + 4} L${x + c - 6},${y + c - 6}" style="stroke:var(--line)"/>`; continue; }
        const p = R.P[i][j];
        s += `<rect x="${x}" y="${y}" width="${c - 2}" height="${c - 2}" rx="3" style="fill:var(--p-${pos ? 'blue' : 'rose'});fill-opacity:${(0.08 + 0.9 * p).toFixed(2)};stroke:${pos ? 'var(--p-blue)' : 'var(--line)'};stroke-width:${pos ? 2 : 1}"/>`;
      }
      for (let i = 0; i < 6; i++) s += `<circle cx="${x0 - 10}" cy="${y0 + i * c + 10}" r="5" style="fill:var(--p-${PAL[i >> 1]})"/><circle cx="${x0 + i * c + 10}" cy="${y0 + 6 * c + 8}" r="5" style="fill:var(--p-${PAL[i >> 1]})"/>`;
      s += `<text class="sm" x="${x0 + 3 * c}" y="${y0 + 6 * c + 30}" text-anchor="middle">blue frame: the partner</text>`;
      return s;
    }
    function render(step) {
      const on = i => step >= i ? (step === i ? 'stage on' : 'stage') : 'stage off';
      const pullOn = step >= 4 && step <= 5, keep = step === 6;
      svg.innerHTML = `<defs><marker id="${mid}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" style="fill:var(--ink-2)"/></marker>` +
        `<clipPath id="${cid}"><rect x="0" y="0" width="70" height="70" rx="6"/></clipPath><filter id="${fid}"><feGaussianBlur stdDeviation="1.4"/></filter></defs>` +
        // 1 image
        `<g class="${on(0)}"><g transform="translate(10,100)"><g clip-path="url(#${cid})">${picture(['blue', 'gold', 'green', 'teal'])}</g><rect class="hl" x="0" y="0" width="70" height="70" rx="6" style="fill:none;stroke:var(--line)"/></g><text class="b" x="45" y="190" text-anchor="middle">image x</text></g>` +
        // 2 views
        `<g class="${on(1)}">${arrow(84, 125, 118, 72)}${arrow(84, 145, 118, 198)}` +
        `<g transform="translate(122,30)"><g clip-path="url(#${cid})"><g transform="translate(-28,-12) scale(1.6)">${picture(['purple', 'orange', 'teal', 'rose'])}</g></g><rect class="hl" x="0" y="0" width="70" height="70" rx="6" style="fill:none;stroke:var(--line)"/></g>` +
        `<g transform="translate(122,170)"><g clip-path="url(#${cid})"><g filter="url(#${fid})">${picture(['slate', 'slate', 'slate', 'slate'], true)}</g></g><rect class="hl" x="0" y="0" width="70" height="70" rx="6" style="fill:none;stroke:var(--line)"/></g>` +
        `<text class="sm" x="157" y="18" text-anchor="middle">crop + color</text><text class="sm" x="157" y="258" text-anchor="middle">flip + gray + blur</text></g>` +
        // 3 encoder
        `<g class="${on(2)}">${arrow(196, 65, 222, 65)}${arrow(196, 205, 222, 205)}${trap(224, 30, 70, 70, 'green', 'f', 'encoder')}${trap(224, 170, 70, 70, 'green', 'f', 'same weights')}` +
        `<path d="M259,104 V164" style="stroke:var(--p-green);stroke-dasharray:4 3;stroke-width:1.5"/>${arrow(296, 65, 314, 65)}${arrow(296, 205, 314, 205)}${vec(316, 38, 6, 'green', 'h')}${vec(316, 178, 6, 'green', 'h′')}</g>` +
        // 4 head
        `<g class="${on(3)}" style="opacity:${keep ? 0.14 : ''}">${arrow(334, 65, 352, 65)}${arrow(334, 205, 352, 205)}${trap(354, 40, 50, 50, 'purple', 'g', 'head')}${trap(354, 180, 50, 50, 'purple', 'g', 'head')}${arrow(406, 65, 424, 65)}${arrow(406, 205, 424, 205)}${vec(426, 47, 4, 'purple', 'z')}${vec(426, 187, 4, 'purple', 'z′')}</g>` +
        // 5 pull
        `<g class="${on(4)}" style="opacity:${keep ? 0.14 : ''}"><path d="M452,70 C492,90 492,180 452,200" style="fill:none;stroke:var(--p-blue);stroke-width:${pullOn ? 2.8 : 1.6}"/>` +
        `<text class="b" x="486" y="132" style="fill:var(--p-blue)">pull</text><text class="sm" x="486" y="148">cos = ${R.S[0][1].toFixed(2)}</text></g>` +
        // 6 push: the batch matrix
        `<g class="${on(5)}" style="opacity:${keep ? 0.14 : ''}">${matrix()}</g>` +
        // 7 keep f
        (keep ? `<rect x="216" y="22" width="150" height="226" rx="10" style="fill:none;stroke:var(--p-blue);stroke-width:2.4;stroke-dasharray:7 4"/><text class="b" x="291" y="264" text-anchor="middle" style="fill:var(--p-blue)">keep f and h</text>` : '');
      $('.c9ssl-msg').innerHTML = STEPS[step].cap;
      el.querySelectorAll('[data-s]').forEach((p, i) => { p.classList.toggle('on', i === step); p.classList.toggle('done', i < step); });
      $('[data-a=back]').disabled = step === 0; $('[data-a=next]').disabled = step === STEPS.length - 1;
    }
    let step = 0, timer = 0;
    function stop() { clearInterval(timer); timer = 0; $('[data-a=play]').textContent = 'Play'; }
    function play() {
      if (timer) { stop(); return; }
      if (reduced()) { step = STEPS.length - 1; render(step); return; }
      step = step >= STEPS.length - 1 ? 0 : step + 1; render(step); $('[data-a=play]').textContent = 'Pause';
      timer = setInterval(() => { if (!el.offsetParent || step >= STEPS.length - 1) { stop(); return; } step++; render(step); if (step >= STEPS.length - 1) stop(); }, 2400);
    }
    $('[data-a=back]').onclick = () => { stop(); step = Math.max(0, step - 1); render(step); };
    $('[data-a=next]').onclick = () => { stop(); step = Math.min(STEPS.length - 1, step + 1); render(step); };
    $('[data-a=play]').onclick = play;
    render(0);
    return { redraw() {}, onSlide() {}, destroy() { stop(); } };
  };

  /* ====================================================================
     c9sslembed: pull pairs together, push the rest apart, on a circle
     ==================================================================== */
  const TAUS = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1];
  W.c9sslembed = function (el) {
    const L = W.c9ssllib, k = ++uid, idT = 'c9ssl-t' + k, idN = 'c9ssl-n' + k, idC = 'c9ssl-x' + k;
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Contrastive learning on a circle')}</b><span class="mini">each color is one image; its two dots are its two views</span></div>
      <div class="bench-b">
        <svg class="c9ssl-svg" viewBox="0 0 300 300" role="img" aria-label="Embeddings of the views on the unit circle; a chord joins the two views of each image"></svg>
        <div class="panel">
          <div class="ctl"><div class="r"><label for="${idT}">Temperature τ</label><output for="${idT}"></output></div><input type="range" id="${idT}" min="0" max="${TAUS.length - 1}" step="1" value="2"></div>
          <div class="ctl"><div class="r"><label for="${idN}">Images in the batch N</label><output for="${idN}"></output></div><input type="range" id="${idN}" min="3" max="8" step="1" value="6"></div>
          <label class="chk"><input type="checkbox" id="${idC}" checked> Push the negatives apart</label>
          <div class="btns"><button class="btn primary" data-a="train">Train</button><button class="btn" data-a="step">10 steps</button><button class="btn" data-a="new">New start</button></div>
          <div class="metrics"><div><span>Loss</span><b data-o="loss"></b></div><div><span>Pairs matched</span><b data-o="acc"></b></div><div><span>Crowding</span><b data-o="crowd"></b></div></div>
          <div class="c9ssl-msg" aria-live="polite"></div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s), svg = $('svg'), iT = $('#' + idT), iN = $('#' + idN), iC = $('#' + idC);
    let seed = 1, th = L.start(+iN.value, seed), steps = 0, raf = 0;
    const tau = () => TAUS[+iT.value], neg = () => iC.checked;
    function draw() {
      const n = th.length / 2, r = L.ntxent(L.unit(th), tau(), true);   // always show the full NT-Xent loss
      iT.previousElementSibling.querySelector('output').textContent = tau().toFixed(2);
      iN.previousElementSibling.querySelector('output').textContent = n + ' (' + 2 * n + ' views)';
      const cx = 150, cy = 150, R0 = 118, P = a => [cx + R0 * Math.cos(a), cy - R0 * Math.sin(a)];
      let s = `<circle class="ax" cx="${cx}" cy="${cy}" r="${R0}"/><line class="ax" x1="${cx - 6}" y1="${cy}" x2="${cx + 6}" y2="${cy}"/><line class="ax" x1="${cx}" y1="${cy - 6}" x2="${cx}" y2="${cy + 6}"/>`;
      for (let i = 0; i < n; i++) { const a = P(th[2 * i]), b = P(th[2 * i + 1]); s += `<line x1="${a[0].toFixed(1)}" y1="${a[1].toFixed(1)}" x2="${b[0].toFixed(1)}" y2="${b[1].toFixed(1)}" style="stroke:var(--p-${PAL[i]});stroke-width:2;opacity:.7"/>`; }
      th.forEach((a, i) => { const p = P(a); s += `<circle cx="${p[0].toFixed(1)}" cy="${p[1].toFixed(1)}" r="${i % 2 ? 6 : 7.5}" style="fill:var(--p-${PAL[i >> 1]});stroke:var(--surface);stroke-width:${i % 2 ? 2.5 : 1.5}"/>`; });
      // mean vector: the crowding arrow
      const cr = L.crowding(th), mc = th.reduce((q, a) => [q[0] + Math.cos(a), q[1] + Math.sin(a)], [0, 0]).map(v => v / th.length);
      s += `<line x1="${cx}" y1="${cy}" x2="${(cx + R0 * mc[0]).toFixed(1)}" y2="${(cy - R0 * mc[1]).toFixed(1)}" style="stroke:var(--ink-2);stroke-width:2;stroke-dasharray:4 3"/>`;
      s += `<text class="sm" x="6" y="292">step ${steps}</text><text class="sm" x="294" y="292" text-anchor="end">dashed: mean vector</text>`;
      svg.innerHTML = s;
      const acc = L.pairAcc(th);
      $('[data-o=loss]').textContent = r.L.toFixed(3).replace('-', '−');
      $('[data-o=acc]').textContent = Math.round(acc * 100) + ' %';
      $('[data-o=crowd]').textContent = cr.toFixed(2);
      const floor = Math.log(2 * n - 1);
      let msg;
      if (steps === 0) msg = `<b>Untrained.</b> The views of all ${n} images sit in one narrow arc, in random order. Press Train: every step is one real gradient step of the NT-Xent loss.`;
      else if (!neg()) msg = acc === 1 ? `<b>Pairs match, but nothing spreads.</b> With only the pull term, the two views of each image meet, yet the images stay bunched (crowding ${cr.toFixed(2)}) and the full loss stays high (${r.L.toFixed(2)}). With a shared encoder this ends in collapse: one output for every input.`
        : `<b>Only the pull term.</b> The two views of each image move toward each other. Nothing pushes different images apart.`;
      else if (acc < 1) msg = `<b>Learning.</b> ${Math.round(acc * 100)} % of the views already have their partner as nearest neighbor. The negatives push the colors apart.`;
      else if (tau() >= 0.7) msg = `<b>Every pair matches, yet the loss stays at ${r.L.toFixed(2)}.</b> At τ = ${tau().toFixed(1)} the scores differ by at most ${(2 / tau()).toFixed(1)}, so the softmax cannot put much weight on the partner. Random guessing among the ${2 * n - 1} other views would give ln(${2 * n - 1}) = ${floor.toFixed(2)}.`;
      else if (cr > 0.3) msg = `<b>Aligned, but not spread evenly.</b> Every partner is the nearest neighbor (loss ${r.L.toFixed(3)}). At this small τ only the nearest negatives push, and their push fades once they are a little way off, so the images stop moving before they share the circle (crowding ${cr.toFixed(2)}).`;
      else msg = `<b>Aligned and spread.</b> Each partner is the nearest neighbor and the images share the circle (crowding ${cr.toFixed(2)}). Loss ${r.L.toFixed(3)}; random guessing would give ln(${2 * n - 1}) = ${floor.toFixed(2)}.`;
      $('.c9ssl-msg').innerHTML = msg;
    }
    function stop() { if (raf) cancelAnimationFrame(raf); raf = 0; $('[data-a=train]').textContent = 'Train'; }
    function run(total) {
      if (raf) { stop(); return; }
      if (reduced()) { th = L.train(th, tau(), neg(), total); steps += total; draw(); return; }
      let left = total, last = 0;
      $('[data-a=train]').textContent = 'Pause';
      const tick = ts => {
        if (!svg.isConnected || !el.offsetParent) { stop(); return; }
        if (ts - last > 30) { th = L.circleStep(th, tau(), neg()); steps++; left--; last = ts; draw(); }
        raf = left > 0 ? requestAnimationFrame(tick) : 0;
        if (!raf) stop();
      };
      raf = requestAnimationFrame(tick);
    }
    function reset() { stop(); th = L.start(+iN.value, seed); steps = 0; draw(); }
    $('[data-a=train]').onclick = () => run(150);
    $('[data-a=step]').onclick = () => { stop(); th = L.train(th, tau(), neg(), 10); steps += 10; draw(); };
    $('[data-a=new]').onclick = () => { seed++; reset(); };
    iN.oninput = reset;
    iT.oninput = draw; iC.onchange = reset;   // a new loss: start again from the same untrained state
    draw();
    return { redraw: draw, onSlide: draw, destroy() { stop(); } };
  };
})();
