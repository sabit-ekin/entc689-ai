/* Chapter 11 (Transformers and large language models), eighth widget file: Section 11.8 (fine-tuning and alignment).
   c11lib8    the models behind the three simulations, also run by tools/figures/fig118.py (with node) to check its numbers:
              forget  a 2-16-1 tanh network "pretrained" on task A (left half of the plane), then fine-tuned on task B
                      (right half), with an optional share of task A data mixed in;
              lora    a constructed rank-3 weight change dW (16 x 16, plus a little noise), fitted by B A with B = 0 at the
                      start, trained by gradient descent; the best possible rank-r error from the singular values;
              beta    the KL-regularized optimum pi*(y) = pi_ref(y) exp(r(y)/beta) / Z over five answers.
   c11forget  catastrophic forgetting: learning rate and data mixing.
   c11lora    low-rank adaptation: the rank r against the error left and the number of trainable values.
   c11beta    the KL penalty: beta against the reward-model score, the true quality and the KL divergence.
   Contract: Widgets.NAME(el, ctx) -> { redraw(), onSlide?(), destroy?() }. Fixed height in every state. */
(function () {
  'use strict';
  const root = typeof window !== 'undefined' ? window : globalThis;
  const W = (root.Widgets = root.Widgets || {});
  let uid = 0;
  const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  function rng(seed) {
    let a = seed >>> 0;
    return () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  }
  function gauss(u) { const a = Math.max(u(), 1e-12), b = u(); return Math.sqrt(-2 * Math.log(a)) * Math.cos(2 * Math.PI * b); }

  /* ---------------- forgetting ---------------- */
  const HID = 16;
  // task A lives in the left half (x1 < 0), task B in the right half; label 1 above the task's own boundary
  const ruleA = (x1, x2) => (x2 > 0.5 * Math.sin(4 * x1) ? 1 : 0);
  const ruleB = (x1, x2) => (x2 < 0.6 - 1.2 * x1 ? 1 : 0);
  function taskData(n, task, seed) {
    const u = rng(seed), X = [], Y = [];
    while (X.length < n) {
      const x1 = u() * 2 - 1, x2 = u() * 2 - 1;
      if (task === 'A' ? x1 > 0 : x1 < 0) continue;
      X.push([x1, x2]); Y.push(task === 'A' ? ruleA(x1, x2) : ruleB(x1, x2));
    }
    return { X, Y };
  }
  function newNet(seed) {
    const u = rng(seed), n = { W1: [], b1: [], W2: [], b2: 0 };
    for (let j = 0; j < HID; j++) { n.W1.push([(u() * 2 - 1) * 2, (u() * 2 - 1) * 2]); n.b1.push(u() * 2 - 1); n.W2.push((u() * 2 - 1) * 0.5); }
    return n;
  }
  const cloneNet = n => ({ W1: n.W1.map(w => w.slice()), b1: n.b1.slice(), W2: n.W2.slice(), b2: n.b2 });
  function prob(n, x1, x2) {
    let z = n.b2;
    for (let j = 0; j < HID; j++) z += n.W2[j] * Math.tanh(n.W1[j][0] * x1 + n.W1[j][1] * x2 + n.b1[j]);
    return 1 / (1 + Math.exp(-z));
  }
  function sgdStep(n, D, lr) {            // one full-batch gradient step on the mean cross-entropy
    const N = D.X.length, g1 = n.W1.map(() => [0, 0]), gb1 = new Array(HID).fill(0), g2 = new Array(HID).fill(0);
    let gb2 = 0;
    for (let i = 0; i < N; i++) {
      const x = D.X[i], h = new Array(HID);
      let z = n.b2;
      for (let j = 0; j < HID; j++) { h[j] = Math.tanh(n.W1[j][0] * x[0] + n.W1[j][1] * x[1] + n.b1[j]); z += n.W2[j] * h[j]; }
      const e = (1 / (1 + Math.exp(-z)) - D.Y[i]) / N;
      gb2 += e;
      for (let j = 0; j < HID; j++) { g2[j] += e * h[j]; const d = e * n.W2[j] * (1 - h[j] * h[j]); g1[j][0] += d * x[0]; g1[j][1] += d * x[1]; gb1[j] += d; }
    }
    for (let j = 0; j < HID; j++) { n.W1[j][0] -= lr * g1[j][0]; n.W1[j][1] -= lr * g1[j][1]; n.b1[j] -= lr * gb1[j]; n.W2[j] -= lr * g2[j]; }
    n.b2 -= lr * gb2;
  }
  const accuracy = (n, D) => D.X.reduce((c, x, i) => c + ((prob(n, x[0], x[1]) > 0.5 ? 1 : 0) === D.Y[i] ? 1 : 0), 0) / D.X.length;
  const FG = { trainA: taskData(200, 'A', 1181), trainB: taskData(200, 'B', 1182), testA: taskData(400, 'A', 1183), testB: taskData(400, 'B', 1184), PRE: 3000, PRE_LR: 2 };
  let BASE = null;
  function pretrained() {                 // "pretraining": 3,000 full-batch steps on task A only (computed once)
    if (!BASE) { BASE = newNet(1185); for (let s = 0; s < FG.PRE; s++) sgdStep(BASE, FG.trainA, FG.PRE_LR); }
    return cloneNet(BASE);
  }
  function fineTuneData(mix) {            // the 200 task B points plus enough task A points to make `mix` of the data
    const nA = Math.round(FG.trainB.X.length * mix / (1 - mix));
    return { X: FG.trainB.X.concat(FG.trainA.X.slice(0, nA)), Y: FG.trainB.Y.concat(FG.trainA.Y.slice(0, nA)), nA };
  }
  function forgetRun(lr, mix, steps) {    // accuracy on held-out A and B after each step
    const n = pretrained(), D = fineTuneData(mix), out = [[accuracy(n, FG.testA), accuracy(n, FG.testB)]];
    for (let s = 0; s < steps; s++) { sgdStep(n, D, lr); out.push([accuracy(n, FG.testA), accuracy(n, FG.testB)]); }
    return out;
  }

  /* ---------------- LoRA ---------------- */
  const LD = 16, LSIG = [3, 1.5, 0.6], LNOISE = 0.03;
  function unit(u) { const v = []; for (let i = 0; i < LD; i++) v.push(gauss(u)); const s = Math.hypot.apply(null, v); return v.map(x => x / s); }
  function makeDW(seed) {                 // a constructed change: three rank-1 pieces plus small noise
    const u = rng(seed), M = [];
    for (let i = 0; i < LD; i++) M.push(new Array(LD).fill(0));
    LSIG.forEach(s => { const a = unit(u), b = unit(u); for (let i = 0; i < LD; i++) for (let j = 0; j < LD; j++) M[i][j] += s * a[i] * b[j]; });
    for (let i = 0; i < LD; i++) for (let j = 0; j < LD; j++) M[i][j] += LNOISE * gauss(u);
    return M;
  }
  const DW = makeDW(1186);
  const frob = M => Math.sqrt(M.reduce((s, r) => s + r.reduce((a, v) => a + v * v, 0), 0));
  function eigSym(S) {                    // Jacobi eigenvalues of a symmetric matrix
    const n = S.length, A = S.map(r => r.slice());
    for (let sweep = 0; sweep < 60; sweep++) {
      let off = 0;
      for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += A[p][q] * A[p][q];
      if (off < 1e-22) break;
      for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) {
        if (Math.abs(A[p][q]) < 1e-300) continue;
        const th = (A[q][q] - A[p][p]) / (2 * A[p][q]), t = Math.sign(th || 1) / (Math.abs(th) + Math.sqrt(th * th + 1)), c = 1 / Math.sqrt(t * t + 1), s = t * c;
        for (let k = 0; k < n; k++) { const akp = A[k][p], akq = A[k][q]; A[k][p] = c * akp - s * akq; A[k][q] = s * akp + c * akq; }
        for (let k = 0; k < n; k++) { const apk = A[p][k], aqk = A[q][k]; A[p][k] = c * apk - s * aqk; A[q][k] = s * apk + c * aqk; }
      }
    }
    return A.map((r, i) => r[i]).sort((a, b) => b - a);
  }
  const SV = (() => { const S = []; for (let i = 0; i < LD; i++) { S.push([]); for (let j = 0; j < LD; j++) { let v = 0; for (let k = 0; k < LD; k++) v += DW[k][i] * DW[k][j]; S[i].push(v); } } return eigSym(S).map(e => Math.sqrt(Math.max(e, 0))); })();
  const NORM = frob(DW);
  const floorRel = r => Math.sqrt(SV.slice(r).reduce((s, v) => s + v * v, 0)) / NORM;   // best rank-r error, relative
  function Lora(r, seed) {
    const u = rng(seed), B = [], A = [];
    for (let i = 0; i < LD; i++) B.push(new Array(r).fill(0));                       // B = 0: the model starts unchanged
    for (let k = 0; k < r; k++) { A.push([]); for (let j = 0; j < LD; j++) A[k].push(gauss(u) / Math.sqrt(LD)); }
    const prod = () => { const P = []; for (let i = 0; i < LD; i++) { P.push(new Array(LD).fill(0)); for (let k = 0; k < r; k++) { const b = B[i][k]; if (b) for (let j = 0; j < LD; j++) P[i][j] += b * A[k][j]; } } return P; };
    let steps = 0;
    function step(lr) {                   // gradient of 1/2 ||BA - dW||^2: dB = E A^T, dA = B^T E
      const P = prod(), E = P.map((row, i) => row.map((v, j) => v - DW[i][j]));
      const gB = B.map((row, i) => row.map((_, k) => { let s = 0; for (let j = 0; j < LD; j++) s += E[i][j] * A[k][j]; return s; }));
      const gA = A.map((row, k) => row.map((_, j) => { let s = 0; for (let i = 0; i < LD; i++) s += B[i][k] * E[i][j]; return s; }));
      for (let i = 0; i < LD; i++) for (let k = 0; k < r; k++) B[i][k] -= lr * gB[i][k];
      for (let k = 0; k < r; k++) for (let j = 0; j < LD; j++) A[k][j] -= lr * gA[k][j];
      steps++;
    }
    const errRel = () => { const P = prod(); return frob(P.map((row, i) => row.map((v, j) => v - DW[i][j]))) / NORM; };
    return { step, prod, errRel, get steps() { return steps; }, r, params: 2 * LD * r };
  }
  const LORA_LR = 0.1, LORA_STEPS = 300;

  /* ---------------- the KL penalty ---------------- */
  // Five possible answers to one prompt. ref: probability under the SFT model; rm: reward-model score;
  // q: the true quality, invented for the example (the reward model only approximates it).
  const ANS = [
    { t: 'Correct and short', ref: 0.30, rm: 1.0, q: 0.9, c: 'teal' },
    { t: 'Correct and detailed', ref: 0.10, rm: 1.6, q: 1.0, c: 'green' },
    { t: 'Vague: "it depends"', ref: 0.35, rm: 0.0, q: 0.3, c: 'slate' },
    { t: 'Wrong: "totally safe"', ref: 0.20, rm: -1.0, q: 0.0, c: 'rose' },
    { t: 'Flattering, partly wrong', ref: 0.05, rm: 2.2, q: 0.4, c: 'orange' }
  ];
  function piStar(beta) {                 // argmax of E[rm] - beta KL(pi || ref): pi ∝ ref exp(rm / beta)
    const m = Math.max.apply(null, ANS.map(a => a.rm / beta)), w = ANS.map(a => a.ref * Math.exp(a.rm / beta - m)), z = w.reduce((s, v) => s + v, 0);
    return w.map(v => v / z);
  }
  function betaStats(beta) {
    const p = piStar(beta);
    return { p, rm: p.reduce((s, v, i) => s + v * ANS[i].rm, 0), q: p.reduce((s, v, i) => s + v * ANS[i].q, 0), kl: p.reduce((s, v, i) => s + (v > 0 ? v * Math.log(v / ANS[i].ref) : 0), 0) };
  }

  W.c11lib8 = { rng, ruleA, ruleB, taskData, FG, pretrained, accuracy, forgetRun, fineTuneData, DW, SV, floorRel, Lora, LORA_LR, LORA_STEPS, LD, ANS, piStar, betaStats };
  if (typeof document === 'undefined') return;

  const G = () => root.GD;
  const reduced = () => (G() && G().reducedMotion) ? G().reducedMotion() : false;
  const pal = n => `--pc:var(--p-${n});--ps:var(--p-${n}-soft)`;
  const pct = v => (100 * v).toFixed(0) + ' %';
  const visible = el => el.isConnected && el.getClientRects().length > 0;

  if (!document.getElementById('c11h-style')) {
    const st = document.createElement('style'); st.id = 'c11h-style';
    st.textContent = `
.c11-fg.bench-b, .c11-lr.bench-b, .c11-bt.bench-b { grid-template-columns: minmax(0, 1.9fr) minmax(0, 1fr); align-items: start; }
.c11-fg svg, .c11-lr svg, .c11-bt svg { width: 100%; height: auto; display: block; max-height: 19em; }
.c11-fg .panel, .c11-lr .panel, .c11-bt .panel { display: grid; gap: .6em; }
.c11-fg .metrics, .c11-lr .metrics, .c11-bt .metrics { margin: 0; }
.c11-fg [data-a=go], .c11-lr [data-a=go] { min-width: 7.2em; }
.c11-fg .say, .c11-lr .say, .c11-bt .say { font: 400 .82em/1.45 var(--ui); background: var(--sunk); border-radius: 8px; padding: .45em .7em; overflow: hidden; height: 4.6em; }
.c11-fg .say b, .c11-lr .say b, .c11-bt .say b { color: var(--ink); }
.c11-fg text, .c11-lr text, .c11-bt text { font: 600 12px var(--ui); fill: var(--ink-2); }
.c11-fg text.ink, .c11-lr text.ink, .c11-bt text.ink { fill: var(--ink); }
.c11-fg text.sm, .c11-lr text.sm, .c11-bt text.sm { font-size: 11px; font-weight: 500; }
.c11-fg .pf, .c11-lr .pf, .c11-bt .pf { fill: var(--ps); stroke: var(--pc); stroke-width: 1.4; }
.c11-fg .ps, .c11-lr .ps, .c11-bt .ps { stroke: var(--pc); fill: none; }
.c11-fg .pd, .c11-lr .pd, .c11-bt .pd { fill: var(--pc); }
.c11-fg .pt, .c11-lr .pt, .c11-bt .pt { fill: var(--pc); }
@container (max-width: 860px) { .c11-fg.bench-b, .c11-lr.bench-b, .c11-bt.bench-b { grid-template-columns: minmax(0, 1fr); } }
@media (max-width: 640px) { .c11-fg .say, .c11-lr .say, .c11-bt .say { height: 7.2em; } }
`;
    document.head.appendChild(st);
  }

  /* ====================================================================
     c11forget: fine-tune on task B, watch task A
     ==================================================================== */
  W.c11forget = function (el) {
    const n = ++uid, MAXS = 300, LRS = [0.1, 0.25, 0.5, 1, 2, 5], MIXES = [0, 0.1, 0.2, 0.3, 0.4];
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Fine-tune and forget')}</b><span class="mini">a 2-16-1 network pretrained on task A (left), fine-tuned on task B (right)</span></div>
      <div class="bench-b c11-fg">
        <div><svg viewBox="0 0 520 300" role="img" aria-labelledby="c11fg-d${n}"><desc id="c11fg-d${n}">Left: the plane, shaded by the network's prediction, with task A points on the left half and task B points on the right half. Right: accuracy on held-out task A and task B points against fine-tuning steps.</desc></svg></div>
        <div class="panel">
          <div class="ctl"><div class="r"><label for="c11fg-lr${n}">learning rate</label><output id="c11fg-lo${n}"></output></div><input type="range" id="c11fg-lr${n}" min="0" max="${LRS.length - 1}" step="1" value="3"></div>
          <div class="ctl"><div class="r"><label for="c11fg-mx${n}">task A data mixed in</label><output id="c11fg-mo${n}"></output></div><input type="range" id="c11fg-mx${n}" min="0" max="${MIXES.length - 1}" step="1" value="0"></div>
          <div class="btns"><button class="btn primary" type="button" data-a="go">Fine-tune</button><button class="btn" type="button" data-a="step">+25 steps</button><button class="btn" type="button" data-a="reset">Reset</button></div>
          <div class="metrics"><div><span>step</span><b class="m-s">0</b></div><div><span>accuracy A</span><b class="m-a">–</b></div><div><span>accuracy B</span><b class="m-b">–</b></div></div>
        </div>
      </div>
      <div class="c11-fg" style="margin-top:.5em"><div class="say" aria-live="polite"></div></div>`;
    const $ = s => el.querySelector(s), svg = $('svg'), say = el.querySelector('.say'), lrS = $(`#c11fg-lr${n}`), mxS = $(`#c11fg-mx${n}`), goB = $('[data-a=go]');
    let net, D, hist, steps, timer = 0;
    const PX = 12, PS = 236, GRID = 24;                                  // the plane: x from PX to PX + PS
    const sx = v => PX + PS * (v + 1) / 2, sy = v => 22 + PS * (1 - (v + 1) / 2);
    const CX0 = 300, CX1 = 508, X = s => CX0 + (CX1 - CX0) * s / MAXS, Y = a => 30 + 210 * (1 - a);
    function reset() {
      stop(); net = pretrained(); D = fineTuneData(MIXES[+mxS.value]); steps = 0;
      hist = [[accuracy(net, FG.testA), accuracy(net, FG.testB)]]; draw();
    }
    function adv(k) { const lr = LRS[+lrS.value]; for (let i = 0; i < k && steps < MAXS; i++) { sgdStep(net, D, lr); steps++; hist.push([accuracy(net, FG.testA), accuracy(net, FG.testB)]); } }
    function draw() {
      $(`#c11fg-lo${n}`).textContent = LRS[+lrS.value];
      $(`#c11fg-mo${n}`).textContent = pct(MIXES[+mxS.value]);
      const p = [], cw = PS / GRID;
      for (let i = 0; i < GRID; i++) for (let j = 0; j < GRID; j++) {
        const x1 = -1 + (i + 0.5) * 2 / GRID, x2 = 1 - (j + 0.5) * 2 / GRID, pr = prob(net, x1, x2);
        p.push(`<rect x="${(PX + i * cw).toFixed(1)}" y="${(22 + j * cw).toFixed(1)}" width="${(cw + 0.3).toFixed(1)}" height="${(cw + 0.3).toFixed(1)}" style="fill:var(--p-${pr > 0.5 ? 'blue' : 'orange'}-soft)"/>`);
      }
      p.push(`<line x1="${sx(0)}" x2="${sx(0)}" y1="22" y2="${22 + PS}" style="stroke:var(--ink-2);stroke-width:1.2;stroke-dasharray:5 4"/>`);
      FG.trainA.X.forEach((x, i) => p.push(`<circle cx="${sx(x[0]).toFixed(1)}" cy="${sy(x[1]).toFixed(1)}" r="2.6" style="fill:var(--p-${FG.trainA.Y[i] ? 'blue' : 'orange'})"/>`));
      FG.trainB.X.forEach((x, i) => p.push(`<rect x="${(sx(x[0]) - 2.4).toFixed(1)}" y="${(sy(x[1]) - 2.4).toFixed(1)}" width="4.8" height="4.8" style="fill:var(--p-${FG.trainB.Y[i] ? 'blue' : 'orange'})"/>`));
      p.push(`<rect x="${PX}" y="22" width="${PS}" height="${PS}" style="fill:none;stroke:var(--line)"/>`);
      p.push(`<text class="ink" x="${sx(-0.5)}" y="14" text-anchor="middle">task A (pretraining)</text><text class="ink" x="${sx(0.5)}" y="14" text-anchor="middle">task B (fine-tuning)</text>`);
      for (let a = 0; a <= 1.001; a += 0.25) p.push(`<line x1="${CX0}" x2="${CX1}" y1="${Y(a)}" y2="${Y(a)}" style="stroke:var(--line)"/><text class="sm" x="${CX0 - 5}" y="${Y(a) + 4}" text-anchor="end">${(100 * a).toFixed(0)}</text>`);
      for (let s = 0; s <= MAXS; s += 100) p.push(`<text class="sm" x="${X(s)}" y="258" text-anchor="middle">${s}</text>`);
      p.push(`<text class="sm" x="${(CX0 + CX1) / 2}" y="274" text-anchor="middle">fine-tuning step</text><text class="sm" x="${(CX0 + CX1) / 2}" y="18" text-anchor="middle">held-out accuracy (%)</text>`);
      const path = k => hist.map((h, s) => `${s ? 'L' : 'M'}${X(s).toFixed(1)},${Y(h[k]).toFixed(1)}`).join('');
      p.push(`<g style="${pal('purple')}"><path class="ps" d="${path(0)}" style="stroke-width:2.6"/><text class="pt" x="${CX0 + 4}" y="292">— task A</text></g>`);
      p.push(`<g style="${pal('teal')}"><path class="ps" d="${path(1)}" style="stroke-width:2.6;stroke-dasharray:6 3"/><text class="pt" x="${CX0 + 80}" y="292">- - task B</text></g>`);
      svg.innerHTML = p.join('');
      const h = hist[hist.length - 1], h0 = hist[0];
      $('.m-s').textContent = steps; $('.m-a').textContent = pct(h[0]); $('.m-b').textContent = pct(h[1]);
      const mix = MIXES[+mxS.value];
      say.innerHTML = steps === 0
        ? `<b>Pretrained on A only:</b> A ${pct(h0[0])}, B ${pct(h0[1])}. Fine-tuning data: 200 B points${mix ? ` + ${D.nA} A points` : ''}. Press Fine-tune.`
        : `<b>Step ${steps}:</b> B ${pct(h0[1])} → ${pct(h[1])}, A ${pct(h0[0])} → ${pct(h[0])}. ` +
          (h0[0] - h[0] > 0.15 ? 'Catastrophic forgetting. Mix in A data, or lower the learning rate (B slows too).'
            : h0[0] - h[0] > 0.05 ? 'Some of A is lost; more A data in the mix keeps more.'
              : 'A is kept while B is learned.');
      goB.textContent = timer ? 'Pause' : (steps >= MAXS ? 'Done' : 'Fine-tune');
    }
    function stop() { if (timer) { clearInterval(timer); timer = 0; } }
    function go() {
      if (timer) { stop(); draw(); return; }
      if (steps >= MAXS) return;
      if (reduced()) { adv(MAXS); draw(); return; }
      timer = setInterval(() => { if (!visible(svg)) { stop(); draw(); return; } adv(5); if (steps >= MAXS) stop(); draw(); }, 60);
      draw();
    }
    goB.addEventListener('click', go);
    $('[data-a=step]').addEventListener('click', () => { adv(25); draw(); });
    $('[data-a=reset]').addEventListener('click', reset);
    lrS.addEventListener('input', reset); mxS.addEventListener('input', reset);
    reset();
    return { redraw: draw, onSlide() { draw(); }, destroy: stop };
  };

  /* ====================================================================
     c11lora: fit a weight change with B A
     ==================================================================== */
  W.c11lora = function (el) {
    const n = ++uid, MAXS = LORA_STEPS;
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Low-rank adaptation')}</b><span class="mini">a 16 × 16 weight change, fitted by B A with B = 0 at the start</span></div>
      <div class="bench-b c11-lr">
        <div><svg viewBox="0 0 520 300" role="img" aria-labelledby="c11lr-d${n}"><desc id="c11lr-d${n}">Three 16 by 16 heat maps: the weight change fine-tuning needs, LoRA's update B times A, and what is left. Below: the error left against training steps, with a dashed line for the best any rank-r update could do.</desc></svg></div>
        <div class="panel">
          <div class="ctl"><div class="r"><label for="c11lr-r${n}">rank r</label><output id="c11lr-ro${n}"></output></div><input type="range" id="c11lr-r${n}" min="1" max="8" step="1" value="1"></div>
          <div class="btns"><button class="btn primary" type="button" data-a="go">Train</button><button class="btn" type="button" data-a="reset">Reset</button></div>
          <div class="metrics"><div><span>trainable values</span><b class="m-p">–</b></div><div><span>error left</span><b class="m-e">–</b></div><div><span>best at rank r</span><b class="m-f">–</b></div></div>
        </div>
      </div>
      <div class="c11-lr" style="margin-top:.5em"><div class="say" aria-live="polite"></div></div>`;
    const $ = s => el.querySelector(s), svg = $('svg'), say = el.querySelector('.say'), rS = $(`#c11lr-r${n}`), goB = $('[data-a=go]');
    let M, hist, timer = 0;
    const MX = Math.max.apply(null, DW.map(r => Math.max.apply(null, r.map(Math.abs))));
    const CS = 9.4, HY = 26;
    function heat(M0, x0, title, c) {
      const p = [`<text class="ink" x="${x0 + 8 * CS}" y="${HY - 8}" text-anchor="middle">${title}</text>`];
      for (let i = 0; i < LD; i++) for (let j = 0; j < LD; j++) {
        const v = M0[i][j], o = Math.min(1, Math.abs(v) / MX);
        p.push(`<rect x="${(x0 + j * CS).toFixed(1)}" y="${(HY + i * CS).toFixed(1)}" width="${CS - 0.6}" height="${CS - 0.6}" style="fill:var(--p-${v >= 0 ? 'blue' : 'rose'});fill-opacity:${o.toFixed(3)}"/>`);
      }
      p.push(`<rect x="${x0 - 1}" y="${HY - 1}" width="${LD * CS + 0.4}" height="${LD * CS + 0.4}" style="fill:none;stroke:var(--${c || 'line'})"/>`);
      return p.join('');
    }
    const LX0 = 52, LX1 = 508, LY0 = 196, LY1 = 268, X = s => LX0 + (LX1 - LX0) * s / MAXS, Y = e => LY1 - (LY1 - LY0) * e;
    function reset() { stop(); M = Lora(+rS.value, 1187); hist = [M.errRel()]; draw(); }
    function adv(k) { for (let i = 0; i < k && M.steps < MAXS; i++) { M.step(LORA_LR); hist.push(M.errRel()); } }
    function draw() {
      const r = +rS.value, P = M.prod(), Rm = P.map((row, i) => row.map((v, j) => DW[i][j] - v)), fl = floorRel(r);
      $(`#c11lr-ro${n}`).textContent = r;
      const p = [heat(DW, 8, 'needed change ΔW'), heat(P, 182, 'LoRA update B A'), heat(Rm, 356, 'left: ΔW − B A')];
      p.push(`<text class="ink" x="171" y="${HY + 80}" text-anchor="middle" style="font-size:16px">≈</text><text class="ink" x="345" y="${HY + 80}" text-anchor="middle" style="font-size:16px"> </text>`);
      [0, 0.5, 1].forEach(e => p.push(`<line x1="${LX0}" x2="${LX1}" y1="${Y(e)}" y2="${Y(e)}" style="stroke:var(--line)"/><text class="sm" x="${LX0 - 5}" y="${Y(e) + 4}" text-anchor="end">${(100 * e).toFixed(0)} %</text>`));
      for (let s = 0; s <= MAXS; s += 100) p.push(`<text class="sm" x="${X(s)}" y="${LY1 + 14}" text-anchor="middle">${s}</text>`);
      p.push(`<text class="sm" x="${(LX0 + LX1) / 2}" y="${LY1 + 28}" text-anchor="middle">training step</text><text class="sm" x="12" y="${(LY0 + LY1) / 2}" text-anchor="middle" transform="rotate(-90 12 ${(LY0 + LY1) / 2})">error left</text>`);
      p.push(`<g style="${pal('gold')}"><line class="ps" x1="${LX0}" x2="${LX1}" y1="${Y(fl)}" y2="${Y(fl)}" style="stroke-dasharray:6 4;stroke-width:1.6"/><text class="pt" x="${LX1}" y="${Y(fl) - 4}" text-anchor="end">best any rank-${r} update can do: ${pct(fl)}</text></g>`);
      p.push(`<g style="${pal('purple')}"><path class="ps" d="${hist.map((e, s) => `${s ? 'L' : 'M'}${X(s).toFixed(1)},${Y(e).toFixed(1)}`).join('')}" style="stroke-width:2.6"/></g>`);
      svg.innerHTML = p.join('');
      const e = hist[hist.length - 1];
      $('.m-p').textContent = `${M.params} of ${LD * LD}`; $('.m-e').textContent = pct(e); $('.m-f').textContent = pct(fl);
      say.innerHTML = M.steps === 0
        ? `<b>Rank ${r}:</b> B starts at zero, so B A = 0: the model starts unchanged. Press Train.`
        : `<b>Rank ${r}, step ${M.steps}:</b> ${pct(e)} still missing. ` +
          (r < 3 ? `ΔW was built from three directions; rank ${r} holds only ${r === 1 ? 'one' : 'two'}. Raise r.`
            : `Rank ${r} holds all three directions; the rest is noise.`);
      goB.textContent = timer ? 'Pause' : (M.steps >= MAXS ? 'Trained' : 'Train');
    }
    function stop() { if (timer) { clearInterval(timer); timer = 0; } }
    function go() {
      if (timer) { stop(); draw(); return; }
      if (M.steps >= MAXS) return;
      if (reduced()) { adv(MAXS); draw(); return; }
      timer = setInterval(() => { if (!visible(svg)) { stop(); draw(); return; } adv(6); if (M.steps >= MAXS) stop(); draw(); }, 50);
      draw();
    }
    goB.addEventListener('click', go);
    $('[data-a=reset]').addEventListener('click', reset);
    rS.addEventListener('input', reset);
    reset();
    return { redraw: draw, onSlide() { draw(); }, destroy: stop };
  };

  /* ====================================================================
     c11beta: how far may the tuned model move from the reference?
     ==================================================================== */
  W.c11beta = function (el) {
    const n = ++uid, B0 = Math.log10(0.05), B1 = Math.log10(20);
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'The KL penalty')}</b><span class="mini">best policy for reward − β · KL: π(y) ∝ π<sub>ref</sub>(y) · e<sup>r(y)/β</sup> (toy numbers)</span></div>
      <div class="bench-b c11-bt">
        <div><svg viewBox="0 0 520 300" role="img" aria-labelledby="c11bt-d${n}"><desc id="c11bt-d${n}">Five possible answers, each with two bars: its probability under the reference model and under the tuned model. Right: the reward-model score and the true quality of the tuned model against beta, on a log axis.</desc></svg></div>
        <div class="panel">
          <div class="ctl"><div class="r"><label for="c11bt-b${n}">β (strength of the KL penalty)</label><output id="c11bt-bo${n}"></output></div><input type="range" id="c11bt-b${n}" min="${B0}" max="${B1}" step="any" value="0"></div>
          <div class="btns"><button class="btn" type="button" data-b="0.05">β = 0.05</button><button class="btn" type="button" data-b="0.7">β = 0.7</button><button class="btn" type="button" data-b="20">β = 20</button></div>
          <div class="metrics"><div><span>reward-model score</span><b class="m-r">–</b></div><div><span>true quality</span><b class="m-q">–</b></div><div><span>KL (nats)</span><b class="m-k">–</b></div></div>
        </div>
      </div>
      <div class="c11-bt" style="margin-top:.5em"><div class="say" aria-live="polite"></div></div>`;
    const $ = s => el.querySelector(s), svg = $('svg'), say = el.querySelector('.say'), bS = $(`#c11bt-b${n}`);
    const BX = 176, BW = 146, RX0 = 368, RX1 = 512, RY0 = 36, RY1 = 238;
    const XB = lb => RX0 + (RX1 - RX0) * (lb - B0) / (B1 - B0);
    const PLOTS = [{ k: 'rm', c: 'orange', t: 'reward-model score', y0: 44, y1: 118, lo: -1.2, hi: 2.4, ticks: [0, 1, 2] },
                   { k: 'q', c: 'green', t: 'true quality', y0: 158, y1: 232, lo: 0.3, hi: 0.8, ticks: [0.4, 0.6, 0.8] }];
    const YP = (P, v) => P.y1 - (P.y1 - P.y0) * (v - P.lo) / (P.hi - P.lo);
    const CURVE = []; for (let k = 0; k <= 80; k++) { const lb = B0 + (B1 - B0) * k / 80; CURVE.push([lb, betaStats(10 ** lb)]); }
    const QBEST = CURVE.reduce((a, b) => (b[1].q > a[1].q ? b : a));
    function draw() {
      const beta = 10 ** +bS.value, S = betaStats(beta), p = [];
      $(`#c11bt-bo${n}`).textContent = beta < 1 ? beta.toFixed(2) : beta.toFixed(1);
      p.push(`<text class="ink" x="4" y="16">Prompt: "Is it safe to eat raw cookie dough?"</text>`);
      p.push(`<text class="sm" x="4" y="34">r = reward-model score, q = true quality</text>`);
      ANS.forEach((a, i) => {
        const y = 48 + i * 48;
        p.push(`<text class="ink" x="${BX - 8}" y="${y + 14}" text-anchor="end">${esc(a.t)}</text><text class="sm" x="${BX - 8}" y="${y + 29}" text-anchor="end">r = ${a.rm.toFixed(1)}, q = ${a.q.toFixed(1)}</text>`);
        p.push(`<rect x="${BX}" y="${y + 4}" width="${(BW * a.ref).toFixed(1)}" height="8" style="fill:var(--line)"/>`);
        p.push(`<g style="${pal(a.c)}"><rect class="pd" x="${BX}" y="${y + 15}" width="${(BW * S.p[i]).toFixed(1)}" height="16" rx="2"/><text class="pt" x="${BX + BW * S.p[i] + 5}" y="${y + 28}">${pct(S.p[i])}</text></g>`);
      });
      p.push(`<text class="sm" x="4" y="296">gray: reference (SFT) model · color: tuned model</text>`);
      const lb = +bS.value;
      PLOTS.forEach(P => {
        P.ticks.forEach(v => p.push(`<line x1="${RX0}" x2="${RX1}" y1="${YP(P, v)}" y2="${YP(P, v)}" style="stroke:var(--line)"/><text class="sm" x="${RX0 - 4}" y="${YP(P, v) + 4}" text-anchor="end">${v}</text>`));
        const d = CURVE.map(([l, s], i) => `${i ? 'L' : 'M'}${XB(l).toFixed(1)},${YP(P, s[P.k]).toFixed(1)}`).join('');
        p.push(`<g style="${pal(P.c)}"><text class="pt" x="${RX0}" y="${P.y0 - 10}">${P.t}</text><path class="ps" d="${d}" style="stroke-width:2.4"/><circle class="pd" cx="${XB(lb)}" cy="${YP(P, S[P.k])}" r="4.5"/></g>`);
      });
      [0.1, 1, 10].forEach(b => p.push(`<text class="sm" x="${XB(Math.log10(b))}" y="${RY1 + 14}" text-anchor="middle">${b}</text>`));
      p.push(`<text class="sm" x="${(RX0 + RX1) / 2}" y="${RY1 + 28}" text-anchor="middle">β (log scale)</text>`);
      p.push(`<line x1="${XB(lb)}" x2="${XB(lb)}" y1="${RY0}" y2="${RY1}" style="stroke:var(--ink-blue);stroke-width:1.4"/>`);
      svg.innerHTML = p.join('');
      $('.m-r').textContent = S.rm.toFixed(2); $('.m-q').textContent = S.q.toFixed(2); $('.m-k').textContent = S.kl.toFixed(2);
      say.innerHTML = beta < 0.2
        ? `<b>β = ${beta.toFixed(2)}: almost no penalty.</b> Nearly all probability goes to the flattering answer the reward model likes best. Quality ${S.q.toFixed(2)}: reward hacking.`
        : beta > 5
          ? `<b>β = ${beta.toFixed(1)}: strong penalty.</b> The model barely moves (KL ${S.kl.toFixed(2)}) and keeps the reference's vague and wrong answers. Quality ${S.q.toFixed(2)}.`
          : `<b>β = ${beta.toFixed(2)}:</b> better answers gain, the loophole gets only ${pct(S.p[4])}. Quality ${S.q.toFixed(2)} (best ${QBEST[1].q.toFixed(2)}, at β ≈ ${(10 ** QBEST[0]).toFixed(2)}).`;
    }
    bS.addEventListener('input', draw);
    el.querySelectorAll('[data-b]').forEach(b => b.addEventListener('click', () => { bS.value = Math.log10(+b.dataset.b); draw(); }));
    draw();
    return { redraw: draw, onSlide() { draw(); } };
  };
})();
