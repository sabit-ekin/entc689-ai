/* Chapter 4 animations (fourth file, the visual-first redo).
   c4squares  residual squares shrink as a guessed line turns into the least-squares line (Section 4.1)
   c4gdsync   the loss curve and the fitted line move together as gradient descent steps (Section 4.2)
   c4search   trial and error: local random search on the loss map, compared with gradient descent (Section 4.2)
     c4lrfit    logistic regression fitting one feature: the curve, the path on the log-loss map and the loss per step (Section 4.3)
   c4knnwalk  one k-NN prediction step by step: every distance, sorted, the k nearest, the vote (Section 4.7)
   c4bagwalk  one bootstrap sample drawn row by row: repeats, distinct rows, out-of-bag rows (Section 4.9)
   c4svmlift  a ring of points lifted to z = x1^2 + x2^2, cut by a plane, and the cut seen as a circle (Section 4.10)
   c4nbwalk   naive Bayes on the ten-day tennis table, step by step: priors, two likelihoods, scores, posteriors (Section 4.11)
   Contract: Widgets.NAME(el, ctx) -> { redraw(), onSlide?(), destroy?() }
   Animations play once when they first scroll into view (or when their slide opens), have a Replay
   button, and jump straight to the end state when the reader prefers reduced motion.
   Pure logic lives in W.c4dlib so it can be tested with node. */
(function () {
  'use strict';
  const root = typeof window !== 'undefined' ? window : globalThis;
  const W = (root.Widgets = root.Widgets || {});
  let uid = 0;

  /* ---------------- pure logic ---------------- */
  function lsq(xs, ys) {
    const n = xs.length, xb = xs.reduce((a, b) => a + b, 0) / n, yb = ys.reduce((a, b) => a + b, 0) / n;
    let sxy = 0, sxx = 0;
    for (let i = 0; i < n; i++) { sxy += (xs[i] - xb) * (ys[i] - yb); sxx += (xs[i] - xb) ** 2; }
    const w = sxy / sxx; return { w, b: yb - w * xb };
  }
  function sse(xs, ys, w, b) { let s = 0; for (let i = 0; i < xs.length; i++) s += (w * xs[i] + b - ys[i]) ** 2; return s; }
  // smooth 0..1 easing
  const ease = t => t < 0 ? 0 : t > 1 ? 1 : t * t * (3 - 2 * t);
  /* c4gdsync data: one parameter, model y = theta x (tools/figures/fig42.py, seed 11) */
  const SX = [0.056, 0.095, 0.148, 0.149, 0.157, 0.166, 0.283, 0.369, 0.489, 0.5, 0.501, 0.535, 0.583, 0.602, 0.64, 0.647, 0.755, 0.781, 0.884, 0.902];
  const SY = [-0.006, -0.017, 0.333, 0.197, 0.049, 0.21, 0.477, 0.547, 0.736, 0.956, 1.069, 0.986, 1.012, 1.194, 1.309, 1.19, 1.505, 1.62, 1.653, 1.609];
  function syncPath(th0, eta, steps) {
    const n = SX.length; let sxx = 0, sxy = 0, syy = 0;
    for (let i = 0; i < n; i++) { sxx += SX[i] * SX[i]; sxy += SX[i] * SY[i]; syy += SY[i] * SY[i]; }
    sxx /= n; sxy /= n; syy /= n;
    const L = t => t * t * sxx - 2 * t * sxy + syy, dL = t => 2 * (t * sxx - sxy);
    const th = [th0];
    for (let k = 0; k < steps; k++) th.push(th[k] - eta * dL(th[k]));
    return { th, L, dL, star: sxy / sxx, limit: 1 / sxx };
  }
  // local random search (slide 47): at each point try P random unit directions of length alpha, keep the best
  // one if it lowers the loss, otherwise halve alpha and stay. Seeded, so every viewer sees the same run.
  function mulberry(a) { return () => { a |= 0; a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
  function randomSearch(L, w0, b0, o) {
    const rnd = mulberry(o.seed || 1), P = o.P, steps = o.steps;
    let w = w0, b = b0, alpha = o.alpha || 1, Lc = L(w, b);
    const path = [{ w, b, L: Lc, alpha }], cand = [], pick = [];
    for (let k = 0; k < steps; k++) {
      const c = []; let best = -1, bestL = Lc;
      for (let j = 0; j < P; j++) {
        const a = 2 * Math.PI * rnd(), dw = alpha * Math.cos(a), db = alpha * Math.sin(a), Lj = L(w + dw, b + db);
        c.push({ dw, db, L: Lj });
        if (Lj < bestL) { bestL = Lj; best = j; }
      }
      cand.push(c); pick.push(best);
      if (best >= 0) { w += c[best].dw; b += c[best].db; Lc = bestL; } else alpha /= 2;
      path.push({ w, b, L: Lc, alpha });
    }
    return { path, cand, pick };
  }

  // logistic regression on one feature (Section 4.3): gradient descent on the mean log loss; pts = [{x, c}]
  const sgm = z => 1 / (1 + Math.exp(-z));
  function lrLoss(pts, w, b) { let L = 0; for (const p of pts) { const s = p.c ? -(w * p.x + b) : (w * p.x + b); L += s > 30 ? s : Math.log1p(Math.exp(s)); } return L / pts.length; }
  function lrPath(pts, w, b, eta, steps) {
    const acc = (w, b) => pts.filter(p => (w * p.x + b >= 0) === (p.c === 1)).length / pts.length;
    const out = [{ w, b, L: lrLoss(pts, w, b), acc: acc(w, b) }];
    for (let k = 0; k < steps; k++) {
      let gw = 0, gb = 0;
      for (const p of pts) { const e = sgm(w * p.x + b) - p.c; gw += e * p.x; gb += e; }
      w -= eta * gw / pts.length; b -= eta * gb / pts.length;
      out.push({ w, b, L: lrLoss(pts, w, b), acc: acc(w, b) });
    }
    return out;
  }
  W.c4dlib = { lsq, sse, ease, syncPath, randomSearch, lrLoss, lrPath };
  if (typeof document === 'undefined') return;

  const G = () => root.GD;
  const tok = n => G().css(n);
  const reduced = () => (G() && G().reducedMotion) ? G().reducedMotion() : false;
  function whenSeen(el, cb) {
    if (!('IntersectionObserver' in root)) { cb(); return { disconnect() {} }; }
    const io = new IntersectionObserver(es => { if (es.some(e => e.isIntersecting)) { io.disconnect(); cb(); } }, { threshold: 0.35 });
    io.observe(el);
    return io;
  }
  if (!document.getElementById('c4d-style')) {
    const st = document.createElement('style'); st.id = 'c4d-style';
    st.textContent = `
.c4d-cv { width: 100%; display: block; }
.c4d-cv:focus-visible { outline: 2px solid var(--ink-blue); outline-offset: 2px; }
.c4d-msg { font: .86em/1.4 var(--ui); color: var(--ink-2); min-height: 4.2em; }
@media (max-width: 760px) { .c4d-msg.c4ds-m { min-height: 5.6em; } }
.c4d-bar { height: .9em; border-radius: .45em; background: var(--sunk); overflow: hidden; margin: .2em 0 .5em; }
.c4d-steps { margin: .1em 0 .5em; padding-left: 1.5em; font: .86em/1.35 var(--ui); color: var(--ink-2); }
.c4d-steps li { padding: .12em .3em; border-radius: .3em; }
.c4d-steps.c4d-g2 { display: grid; grid-template-columns: 1fr 1fr; column-gap: 1.6em; }
@media (max-width: 760px) { .c4d-steps.c4d-g2 { grid-template-columns: 1fr; } }
.c4d-steps li.on { color: var(--ink); background: var(--p-blue-soft); font-weight: 700; }
.c4d-steps li.done { color: var(--ink); }
.c4d-bar > i { display: block; height: 100%; background: var(--p-orange); border-radius: .45em; }
.c4d-seg { display: flex; flex-wrap: wrap; gap: .3em; align-items: center; margin: 0 0 .45em; font: .86em var(--ui); color: var(--ink-2); }
.c4d-seg > span { min-width: 2.4em; }
.c4d-seg > .c4d-sp { width: .5em; }
.c4d-msg.c4d-nbm { min-height: 7.4em; }
html.slides .bench[data-widget=c4nbwalk] .c4d-msg { font-size: .8em; }
@media (max-width: 760px) { .c4d-msg.c4d-nbm { min-height: 9.8em; } }
.c4d-seg .btn { padding: .2em .6em; }
.c4d-seg .btn[aria-pressed=true] { box-shadow: inset 0 0 0 2px currentColor; font-weight: 700; color: var(--ink); }
`;
    document.head.appendChild(st);
  }

  /* ====================================================================
     c4squares: the squares shrink as the line turns into the best line
     ==================================================================== */
  W.c4squares = function (el) {
    const id = 'c4sq' + (++uid);
    const xs = [1, 2, 3, 4, 5], ys = [1.9, 1.1, 2.9, 2.0, 3.0];
    const start = { w: -0.35, b: 3.3 }, best = lsq(xs, ys);
    const s0 = sse(xs, ys, start.w, start.b), s1 = sse(xs, ys, best.w, best.b);
    let t = 1, raf = 0, last = 0, seen = null;
    el.innerHTML = `
      <div class="bench-h"><b>${(el.dataset.title || 'Animation').replace(/</g, '&lt;')}</b><span class="mini">five points; the orange squares have area r²</span></div>
      <div class="bench-b">
        <div class="panel"><canvas class="c4d-cv" aria-label="Five points, a line and a square on each residual. The line turns from a poor guess into the least-squares line and the squares shrink."></canvas></div>
        <div class="panel">
          <div class="metrics"><div><b data-m="w">-</b><span>slope w</span></div><div><b data-m="b">-</b><span>intercept b</span></div><div><b data-m="s">-</b><span>sum of squares</span></div></div>
          <div class="mini">Total orange area, compared with the starting guess</div>
          <div class="c4d-bar"><i data-m="bar"></i></div>
          <div class="btns"><button class="btn primary" data-a="play">Replay</button><button class="btn" data-a="end">Jump to end</button></div>
          <p class="c4d-msg" data-m="msg"></p>
        </div>
      </div>`;
    const cv = el.querySelector('canvas'), $ = s => el.querySelector(s);
    function params() { const e = ease(t); return { w: start.w + e * (best.w - start.w), b: start.b + e * (best.b - start.b) }; }
    function draw() {
      if (!cv.offsetParent) return;
      const { ctx, w, h } = G().fit(cv, 1.45);
      ctx.clearRect(0, 0, w, h);
      const ink2 = tok('--ink-2'), line = tok('--line'), font = tok('--ui');
      const padL = 30, padB = 24, U = Math.min((w - padL - 8) / 6.2, (h - padB - 8) / 4.2);
      const X = v => padL + v * U, Y = v => h - padB - v * U;
      ctx.strokeStyle = line; ctx.lineWidth = 1.2; ctx.beginPath(); ctx.moveTo(padL, Y(4.2)); ctx.lineTo(padL, Y(0)); ctx.lineTo(X(6.2), Y(0)); ctx.stroke();
      ctx.fillStyle = ink2; ctx.font = `600 ${Math.max(11, Math.round(U / 6))}px ${font}`; ctx.textAlign = 'center';
      for (let v = 1; v <= 6; v++) ctx.fillText(String(v), X(v), Y(0) + 16);
      ctx.textAlign = 'right'; for (let v = 1; v <= 4; v++) ctx.fillText(String(v), padL - 6, Y(v) + 4);
      const p = params();
      // squares
      const orange = tok('--p-orange');
      for (let i = 0; i < xs.length; i++) {
        const yh = p.w * xs[i] + p.b, r = yh - ys[i], top = Math.max(yh, ys[i]);
        ctx.globalAlpha = 0.28; ctx.fillStyle = orange; ctx.fillRect(X(xs[i]), Y(top), Math.abs(r) * U, Math.abs(r) * U);
        ctx.globalAlpha = 0.9; ctx.strokeStyle = orange; ctx.lineWidth = 1.2; ctx.strokeRect(X(xs[i]), Y(top), Math.abs(r) * U, Math.abs(r) * U);
        ctx.globalAlpha = 1;
        ctx.strokeStyle = tok(r < 0 ? '--p-rose' : '--p-teal'); ctx.lineWidth = 3;
        ctx.beginPath(); ctx.moveTo(X(xs[i]), Y(ys[i])); ctx.lineTo(X(xs[i]), Y(yh)); ctx.stroke();
      }
      // line, clipped to the plot
      ctx.save(); ctx.beginPath(); ctx.rect(padL, Y(4.2), X(6.2) - padL, Y(0) - Y(4.2)); ctx.clip();
      ctx.strokeStyle = tok('--p-purple'); ctx.lineWidth = 3.2;
      ctx.beginPath(); ctx.moveTo(X(0), Y(p.b)); ctx.lineTo(X(6.2), Y(p.w * 6.2 + p.b)); ctx.stroke(); ctx.restore();
      ctx.fillStyle = tok('--p-blue');
      for (let i = 0; i < xs.length; i++) { ctx.beginPath(); ctx.arc(X(xs[i]), Y(ys[i]), Math.max(4.5, U / 13), 0, 2 * Math.PI); ctx.fill(); }
      const s = sse(xs, ys, p.w, p.b);
      $('[data-m=w]').textContent = p.w.toFixed(2); $('[data-m=b]').textContent = p.b.toFixed(2); $('[data-m=s]').textContent = s.toFixed(2);
      $('[data-m=bar]').style.width = (100 * s / s0).toFixed(1) + '%';
      $('[data-m=msg]').textContent = t >= 1
        ? `The least-squares line: total area ${s1.toFixed(2)}, down from ${s0.toFixed(2)}. No other line leaves less orange.`
        : 'The line turns and slides; every square shrinks or grows with its residual.';
    }
    function stop() { cancelAnimationFrame(raf); raf = 0; }
    function play() {
      stop();
      if (reduced()) { t = 1; draw(); return; }
      t = 0; last = 0;
      const secs = 3.2;
      const step = ts => {
        if (!cv.offsetParent) { stop(); return; }
        if (!last) last = ts;
        t = Math.min(1, t + (ts - last) / 1000 / secs); last = ts;
        draw();
        if (t < 1) raf = requestAnimationFrame(step); else raf = 0;
      };
      raf = requestAnimationFrame(step);
    }
    $('[data-a=play]').onclick = play;
    $('[data-a=end]').onclick = () => { stop(); t = 1; draw(); };
    t = 1; draw();
    seen = whenSeen(el, () => { if (!reduced()) play(); });
    return { redraw: draw, onSlide() { if (!reduced()) play(); else draw(); }, destroy() { stop(); seen && seen.disconnect(); } };
  };

  /* ====================================================================
     c4gdsync: the loss curve and the fitted line move together (Section 4.2)
     One parameter: the model is y = theta * x, the loss L(theta) = mean((theta x - y)^2).
     Data from tools/figures/fig42.py (seed 11), so the numbers in the notes match.
     ==================================================================== */
  W.c4gdsync = function (el) {
    const id = 'c4gs' + (++uid), STEPS = 12, TH0 = 0.2;
    let eta = 0.8, k = STEPS, timer = 0, seen = null, P = syncPath(TH0, eta, STEPS);
    el.innerHTML = `
      <div class="bench-h"><b>${(el.dataset.title || 'Animation').replace(/</g, '&lt;')}</b><span class="mini">model y = θx, loss = mean squared error</span></div>
      <div class="bench-b">
        <div class="panel"><canvas class="c4d-cv" aria-label="Left: the loss as a function of the parameter theta, with the current point, its tangent and the steps taken so far. Right: the data and the line y = theta x for the current step."></canvas></div>
        <div class="panel">
          <div class="metrics"><div><b data-m="k">-</b><span>step k</span></div><div><b data-m="t">-</b><span>θ</span></div><div><b data-m="L">-</b><span>loss</span></div></div>
          <div class="ctl"><div class="r"><label for="${id}-eta">learning rate η</label><output data-m="eta"></output></div><input type="range" id="${id}-eta" min="0.2" max="3.8" step="0.1" value="${eta}"></div>
          <div class="btns"><button class="btn primary" data-a="play">Replay</button><button class="btn" data-a="step">Step</button><button class="btn" data-a="end">Jump to end</button></div>
          <p class="c4d-msg" data-m="msg"></p>
        </div>
      </div>`;
    const cv = el.querySelector('canvas'), $ = s => el.querySelector(s), rng = $('input[type=range]');
    function draw() {
      if (!cv.offsetParent) return;
      const { ctx, w, h } = G().fit(cv, 1.75);
      ctx.clearRect(0, 0, w, h);
      const ink2 = tok('--ink-2'), line = tok('--line'), font = tok('--ui');
      const fs = Math.max(10, Math.round(h / 17)), gap = w * 0.06, pw = (w - gap) / 2, padL = fs * 2.2, padB = fs * 2.7, padT = fs * 1.6;
      ctx.font = `600 ${fs}px ${font}`; ctx.lineWidth = 1.2;
      // left: loss curve over theta in [-0.6, 4.4]
      const T0 = -0.3, T1 = 4.0, Lmax = 1.05 * Math.max(P.L(T0), P.L(T1));
      const X = t => padL + (t - T0) / (T1 - T0) * (pw - padL - 6), Y = v => h - padB - v / Lmax * (h - padB - padT);
      ctx.strokeStyle = line; ctx.beginPath(); ctx.moveTo(padL, padT - 4); ctx.lineTo(padL, h - padB); ctx.lineTo(pw - 4, h - padB); ctx.stroke();
      ctx.fillStyle = ink2; ctx.textAlign = 'center';
      for (let v = 0; v <= 4; v++) ctx.fillText(String(v), X(v), h - padB + fs * 1.15);
      ctx.fillText('parameter θ', (padL + pw) / 2, h - fs * 0.25);
      ctx.textAlign = 'left'; ctx.fillText('loss L(θ)', padL + 4, padT - fs * 0.45);
      ctx.save(); ctx.beginPath(); ctx.rect(padL, 0, pw - padL, h - padB); ctx.clip();
      ctx.strokeStyle = tok('--p-teal'); ctx.lineWidth = 2.6; ctx.beginPath();
      for (let i = 0; i <= 120; i++) { const t = T0 + (T1 - T0) * i / 120; i ? ctx.lineTo(X(t), Y(P.L(t))) : ctx.moveTo(X(t), Y(P.L(t))); }
      ctx.stroke();
      // the steps so far
      ctx.strokeStyle = tok('--p-orange'); ctx.lineWidth = 1.6; ctx.setLineDash([4, 3]); ctx.beginPath();
      for (let j = 0; j <= k; j++) { const t = P.th[j]; j ? ctx.lineTo(X(t), Y(P.L(t))) : ctx.moveTo(X(t), Y(P.L(t))); }
      ctx.stroke(); ctx.setLineDash([]);
      for (let j = 0; j < k; j++) { ctx.fillStyle = tok('--p-orange'); ctx.globalAlpha = 0.55; ctx.beginPath(); ctx.arc(X(P.th[j]), Y(P.L(P.th[j])), 3.5, 0, 7); ctx.fill(); }
      ctx.globalAlpha = 1;
      const tc = P.th[k];
      if (Math.abs(tc) < 50) {
        const s = P.dL(tc), dt = 0.7;
        ctx.strokeStyle = ink2; ctx.lineWidth = 1.4; ctx.setLineDash([2, 3]); ctx.beginPath();
        ctx.moveTo(X(tc - dt), Y(P.L(tc) - s * dt)); ctx.lineTo(X(tc + dt), Y(P.L(tc) + s * dt)); ctx.stroke(); ctx.setLineDash([]);
        ctx.fillStyle = tok('--p-rose'); ctx.beginPath(); ctx.arc(X(tc), Y(P.L(tc)), 7, 0, 7); ctx.fill();
      }
      ctx.restore();
      // right: data and the current line
      const ox = pw + gap, pl = padL * 0.9;
      const U = v => ox + pl + v * (pw - pl - 6), V = v => h - padB - (v + 0.1) / 2.2 * (h - padB - padT);
      ctx.strokeStyle = line; ctx.lineWidth = 1.2; ctx.beginPath(); ctx.moveTo(ox + pl, padT - 4); ctx.lineTo(ox + pl, h - padB); ctx.lineTo(ox + pw - 4, h - padB); ctx.stroke();
      ctx.fillStyle = ink2; ctx.textAlign = 'center';
      for (const v of [0, 0.5, 1]) ctx.fillText(String(v), U(v), h - padB + fs * 1.15);
      ctx.fillText('input x', ox + (pl + pw) / 2, h - fs * 0.25);
      ctx.textAlign = 'right'; for (const v of [0, 1, 2]) ctx.fillText(String(v), ox + pl - 5, V(v) + fs * 0.35);
      ctx.save(); ctx.beginPath(); ctx.rect(ox + pl, padT - 6, pw - pl, h - padB - padT + 6); ctx.clip();
      for (let j = Math.max(0, k - 3); j <= k; j++) {
        ctx.strokeStyle = tok('--p-purple'); ctx.globalAlpha = j === k ? 1 : 0.18 + 0.12 * (j - k + 3); ctx.lineWidth = j === k ? 3 : 1.6;
        ctx.beginPath(); ctx.moveTo(U(0), V(0)); ctx.lineTo(U(1), V(P.th[j])); ctx.stroke();
      }
      ctx.globalAlpha = 1; ctx.fillStyle = tok('--p-blue');
      for (let i = 0; i < SX.length; i++) { ctx.beginPath(); ctx.arc(U(SX[i]), V(SY[i]), 4, 0, 7); ctx.fill(); }
      ctx.restore();
      const Lk = P.L(tc), diverged = !(Math.abs(tc) < 1e3) || Math.abs(tc - P.star) > Math.abs(TH0 - P.star) + 0.05;
      $('[data-m=k]').textContent = k; $('[data-m=t]').textContent = Math.abs(tc) < 1e4 ? tc.toFixed(3) : '∞';
      $('[data-m=L]').textContent = Lk < 1e4 ? Lk.toFixed(3) : '∞'; $('[data-m=eta]').textContent = eta.toFixed(1);
      $('[data-m=msg]').textContent = k === 0 ? `Start at θ = ${TH0}. The tangent's slope is the gradient; the step goes against it.`
        : diverged ? `η = ${eta.toFixed(1)} is above 2 / L″ = ${P.limit.toFixed(2)}: every step overshoots further and the loss grows.`
        : Math.abs(tc - P.star) < 0.005 ? `Settled at θ = ${P.star.toFixed(3)}, the bottom of the bowl. The line fits the data.`
        : `Step ${k}: θ moved by −η·L′(θ). Steep slope, big step; gentle slope, small step.`;
    }
    function stop() { clearInterval(timer); timer = 0; }
    function play() {
      stop();
      if (reduced()) { k = STEPS; draw(); return; }
      k = 0; draw();
      timer = setInterval(() => { if (!cv.offsetParent) { stop(); return; } k++; draw(); if (k >= STEPS) stop(); }, 650);
    }
    rng.oninput = () => { eta = +rng.value; P = syncPath(TH0, eta, STEPS); stop(); k = 0; draw(); };
    rng.onchange = () => play();
    $('[data-a=play]').onclick = play;
    $('[data-a=step]').onclick = () => { stop(); k = k >= STEPS ? 0 : k + 1; draw(); };
    $('[data-a=end]').onclick = () => { stop(); k = STEPS; draw(); };
    draw();
    seen = whenSeen(el, () => { if (!reduced()) play(); });
    return { redraw: draw, onSlide() { if (!reduced()) play(); else draw(); }, destroy() { stop(); seen && seen.disconnect(); } };
  };

  /* ====================================================================
     c4search: trial and error (local random search) versus the gradient
     ==================================================================== */
  W.c4search = function (el) {
    const id = 'c4rs' + (++uid), STEPS = 30, START = { w: -0.5, b: 4 }, SEED = 4;
    let P = 8, k = 0, timer = 0, seen = null, showGD = false, R = null, GDp = null;
    el.innerHTML = `
      <div class="bench-h"><b>${(el.dataset.title || 'Simulation').replace(/</g, '&lt;')}</b><span class="mini">dotted: directions tried · solid: the one kept</span></div>
      <div class="bench-b">
        <div class="panel"><canvas class="c4d-cv" aria-label="Contour map of the loss over slope w and intercept b. From the current point, several random directions are tried (dotted); the one with the lowest loss is kept (solid). The path of kept steps runs toward the minimum."></canvas></div>
        <div class="panel">
          <div class="metrics"><div><b data-m="k">-</b><span>step k</span></div><div><b data-m="n">-</b><span>loss evaluations</span></div><div><b data-m="L">-</b><span>loss</span></div></div>
          <div class="ctl"><div class="r"><label for="${id}-p">directions tried per step</label><output data-m="p"></output></div><input type="range" id="${id}-p" min="1" max="16" step="1" value="${P}"></div>
          <label class="chk"><input type="checkbox" data-a="gd"> show −∇L and gradient descent at equal cost</label>
          <div class="btns"><button class="btn primary" data-a="play">Replay</button><button class="btn" data-a="step">Step</button><button class="btn" data-a="end">Jump to end</button></div>
          <p class="c4d-msg" data-m="msg" style="min-height:5.7em"></p>
        </div>
      </div>`;
    const cv = el.querySelector('canvas'), $ = s => el.querySelector(s), rng = $('input[type=range]'), chk = $('input[type=checkbox]');
    function compute() {
      const g = G();
      R = randomSearch(g.loss, START.w, START.b, { P, steps: STEPS, seed: SEED, alpha: 1 });
      GDp = g.run({ w0: START.w, b0: START.b, eta: 0.1, steps: STEPS * 16 });
    }
    function arrowTo(ctx, x0, y0, x1, y1, col, wdt, dash) {
      ctx.strokeStyle = col; ctx.fillStyle = col; ctx.lineWidth = wdt; ctx.setLineDash(dash || []);
      ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke(); ctx.setLineDash([]);
      if (dash) return;
      const a = Math.atan2(y1 - y0, x1 - x0), hd = 9;
      ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x1 - hd * Math.cos(a - 0.4), y1 - hd * Math.sin(a - 0.4)); ctx.lineTo(x1 - hd * Math.cos(a + 0.4), y1 - hd * Math.sin(a + 0.4)); ctx.closePath(); ctx.fill();
    }
    function draw() {
      if (!cv.offsetParent) return;
      const g = G(), { ctx, w, h, dpr } = g.fit(cv, 1.7), m = g.mapper(g.VIEW, w, h);
      const c = { low: tok('--c-low'), high: tok('--c-high'), line: tok('--c-line') };
      g.contour(ctx, w, h, dpr, c); g.drawStar(ctx, m, tok('--ink'));
      const orange = tok('--p-orange'), ink = tok('--ink'), ink2 = tok('--ink-2'), teal = tok('--p-teal');
      if (showGD) g.drawPath(ctx, m, GDp.slice(0, k * P + 1), null, tok('--ink-blue'), { width: 2, ring: false });
      // the kept steps so far
      const p = R.path;
      ctx.strokeStyle = orange; ctx.lineWidth = 2.4; ctx.lineJoin = 'round'; ctx.beginPath();
      for (let j = 0; j <= k; j++) { const X = m.x(p[j].w), Y = m.y(p[j].b); j ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y); }
      ctx.stroke(); ctx.fillStyle = orange;
      for (let j = 0; j < k; j++) { ctx.beginPath(); ctx.arc(m.x(p[j].w), m.y(p[j].b), 2.6, 0, 7); ctx.fill(); }
      // the directions tried from the current point (the next step)
      const q = p[k], X0 = m.x(q.w), Y0 = m.y(q.b);
      if (k < STEPS) {
        const cs = R.cand[k], best = R.pick[k];
        cs.forEach((d, j) => { if (j !== best) arrowTo(ctx, X0, Y0, m.x(q.w + d.dw), m.y(q.b + d.db), d.L < q.L ? teal : ink2, 1.6, [3, 3]); });
        if (best >= 0) arrowTo(ctx, X0, Y0, m.x(q.w + cs[best].dw), m.y(q.b + cs[best].db), ink, 2.6);
        if (showGD) { const gr = g.grad(q.w, q.b), n = Math.hypot(gr[0], gr[1]) || 1; arrowTo(ctx, X0, Y0, m.x(q.w - q.alpha * gr[0] / n), m.y(q.b - q.alpha * gr[1] / n), tok('--ink-blue'), 2.6); }
      }
      ctx.fillStyle = orange; ctx.strokeStyle = ink; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.arc(X0, Y0, 6, 0, 7); ctx.fill(); ctx.stroke();
      const evals = k * P;
      $('[data-m=k]').textContent = k; $('[data-m=n]').textContent = evals; $('[data-m=L]').textContent = q.L.toFixed(3); $('[data-m=p]').textContent = P;
      const none = k < STEPS && R.pick[k] < 0;
      let msg;
      if (showGD) {
        const gq = GDp[Math.min(k * P, GDp.length - 1)];
        let ang = '';
        if (k < STEPS && !none) {
          const gr = g.grad(q.w, q.b), d = R.cand[k][R.pick[k]], cs = -(gr[0] * d.dw + gr[1] * d.db) / (Math.hypot(gr[0], gr[1]) * Math.hypot(d.dw, d.db));
          ang = `Kept direction: ${Math.round(Math.acos(Math.max(-1, Math.min(1, cs))) * 180 / Math.PI)}° off −∇L (blue). `;
        }
        msg = ang + `Gradient descent with the same ${evals} evaluations: loss ${gq.L.toFixed(3)}.`;
      } else msg = k === 0 ? `Try ${P} random direction${P > 1 ? 's' : ''} of length ${q.alpha}; keep the one with the lowest loss.`
        : k >= STEPS ? `Done: loss ${q.L.toFixed(3)} after ${evals} loss evaluations (minimum ${g.Lmin.toFixed(3)}).`
        : none ? `Next step: no direction lowers the loss, so stay and halve the step length.`
        : `Next step: ${R.cand[k].filter(d => d.L < q.L).length} of ${P} directions go downhill (teal); the best is kept.`;
      $('[data-m=msg]').textContent = msg;
    }
    function stop() { clearInterval(timer); timer = 0; }
    function play() {
      stop();
      if (reduced()) { k = STEPS; draw(); return; }
      k = 0; draw();
      timer = setInterval(() => { if (!cv.offsetParent) { stop(); return; } k++; draw(); if (k >= STEPS) stop(); }, 420);
    }
    compute();
    rng.oninput = () => { P = +rng.value; compute(); stop(); k = 0; draw(); };
    rng.onchange = () => play();
    chk.onchange = () => { showGD = chk.checked; draw(); };
    $('[data-a=play]').onclick = play;
    $('[data-a=step]').onclick = () => { stop(); k = k >= STEPS ? 0 : k + 1; draw(); };
    $('[data-a=end]').onclick = () => { stop(); k = STEPS; draw(); };
    draw();
    seen = whenSeen(el, () => { if (!reduced()) play(); });
    return { redraw: draw, onSlide() { if (!reduced()) play(); else { k = STEPS; draw(); } }, destroy() { stop(); seen && seen.disconnect(); } };
  };
  /* ====================================================================
     c4lrfit: one-feature logistic regression trained by gradient descent,
     seen three ways: the curve on the data, the path on the log-loss map
     over (w, b), and the loss per step. Same points as c4sigmoid (4.3).
     ==================================================================== */
  W.c4lrfit = function (el) {
    const id = 'c4lf' + (++uid), STEPS = 40, W0 = -1, B0 = 1.5, VW = [-2.5, 3.5], VB = [-2.5, 3];
    let eta = 1, k = 0, timer = 0, seen = null, path = null, heat = null, heatKey = '';
    const pts = root.C4A.points1d(), best = root.C4A.logFit1d(pts);
    el.innerHTML = `
      <div class="bench-h"><b>${(el.dataset.title || 'Simulation').replace(/</g, '&lt;')}</b><span class="mini">one color per step: green first, red last</span></div>
      <div class="bench-b">
        <div class="panel"><canvas class="c4d-cv" aria-label="Left: 24 labeled points on one feature and the logistic curve after the current step. Right: the log loss over w and b as a shaded map, with the gradient-descent path. Bottom: the loss after each step."></canvas></div>
        <div class="panel">
          <div class="metrics"><div><b data-m="k">-</b><span>step k</span></div><div><b data-m="L">-</b><span>log loss</span></div><div><b data-m="a">-</b><span>accuracy</span></div></div>
          <div class="ctl"><div class="r"><label for="${id}-e">learning rate η</label><output data-m="e"></output></div><input type="range" id="${id}-e" min="0.2" max="4" step="0.2" value="${eta}"></div>
          <div class="btns"><button class="btn primary" data-a="play">Replay</button><button class="btn" data-a="step">Step</button><button class="btn" data-a="end">Jump to end</button></div>
          <p class="c4d-msg" data-m="msg" style="min-height:4.4em"></p>
        </div>
      </div>`;
    const cv = el.querySelector('canvas'), $ = s => el.querySelector(s), rng = $('input[type=range]');
    const rgbOf = s => { s = (s || '').trim(); if (s[0] === '#') { const h = s.length === 4 ? s.slice(1).split('').map(c => c + c).join('') : s.slice(1, 7); return [0, 2, 4].map(i => parseInt(h.slice(i, i + 2), 16)); } const m = s.match(/[\d.]+/g); return m ? m.slice(0, 3).map(Number) : [128, 128, 128]; };
    const mixc = (a, b, t) => a.map((v, i) => Math.round(v + (b[i] - v) * t));
    const css = c => `rgb(${c[0]},${c[1]},${c[2]})`;
    function stepCol(j) {   // green -> gold -> rose, as in the three-view figure of Section 4.2
      const t = j / STEPS, G = rgbOf(tok('--p-green')), Y = rgbOf(tok('--p-gold')), R = rgbOf(tok('--p-rose'));
      return css(t < 0.5 ? mixc(G, Y, t * 2) : mixc(Y, R, t * 2 - 1));
    }
    function buildHeat(pw, ph) {
      const key = pw + 'x' + ph + tok('--c-low') + tok('--c-high');
      if (key === heatKey) return heat;
      const nx = Math.max(40, Math.round(pw / 2)), ny = Math.max(30, Math.round(ph / 2)), off = document.createElement('canvas');
      off.width = nx; off.height = ny;
      const oc = off.getContext('2d'), im = oc.createImageData(nx, ny), lo = rgbOf(tok('--c-low')), hi = rgbOf(tok('--c-high'));
      const lmin = Math.log(best.loss), lmax = Math.log(lrLoss(pts, VW[0], VB[1]) + 1);
      for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
        const w = VW[0] + (VW[1] - VW[0]) * (i + 0.5) / nx, b = VB[1] - (VB[1] - VB[0]) * (j + 0.5) / ny;
        let t = (Math.log(lrLoss(pts, w, b)) - lmin) / (lmax - lmin); t = Math.max(0, Math.min(1, t));
        const band = Math.floor(t * 11) / 11, c = mixc(lo, hi, band), o = 4 * (j * nx + i);
        im.data[o] = c[0]; im.data[o + 1] = c[1]; im.data[o + 2] = c[2]; im.data[o + 3] = 255;
      }
      oc.putImageData(im, 0, 0); heat = off; heatKey = key; return heat;
    }
    function draw() {
      if (!cv.offsetParent || !path) return;
      const g = G(), { ctx, w, h } = g.fit(cv, 1.55), ink = tok('--ink'), ink2 = tok('--ink-2'), line = tok('--line'), font = tok('--ui') || 'sans-serif';
      const fs = Math.max(10, Math.min(13, w / 46)), pad = fs * 0.6, cur = path[k];
      ctx.clearRect(0, 0, w, h); ctx.font = `${fs}px ${font}`; ctx.textBaseline = 'middle';
      const topH = h * 0.6, half = w / 2;
      // ---- left: data and curve ----
      const L = { x0: pad + fs * 1.6, x1: half - pad, y0: pad + fs * 0.4, y1: topH - fs * 1.6 };
      const XL = -4.6, XR = 4.6, X = x => L.x0 + (x - XL) / (XR - XL) * (L.x1 - L.x0), Y = p => L.y1 - (p + 0.08) / 1.16 * (L.y1 - L.y0);
      ctx.strokeStyle = line; ctx.lineWidth = 1;
      [0, 0.5, 1].forEach(p => { ctx.setLineDash(p === 0.5 ? [4, 4] : []); ctx.beginPath(); ctx.moveTo(L.x0, Y(p)); ctx.lineTo(L.x1, Y(p)); ctx.stroke(); });
      ctx.setLineDash([]); ctx.fillStyle = ink2; ctx.textAlign = 'right';
      [0, 0.5, 1].forEach(p => ctx.fillText(String(p), L.x0 - 4, Y(p)));
      ctx.textAlign = 'center'; ctx.fillText('feature x', (L.x0 + L.x1) / 2, L.y1 + fs * 1.05);
      const curve = (q, col, wd) => { ctx.strokeStyle = col; ctx.lineWidth = wd; ctx.beginPath(); for (let i = 0; i <= 90; i++) { const x = XL + (XR - XL) * i / 90, yy = Y(sgm(q.w * x + q.b)); i ? ctx.lineTo(X(x), yy) : ctx.moveTo(X(x), yy); } ctx.stroke(); };
      ctx.globalAlpha = 0.35;
      for (let j = 0; j < k; j += 5) curve(path[j], stepCol(j), 1.4);
      ctx.globalAlpha = 1; curve(cur, ink, 2.8);
      const c0 = tok('--p-rose'), c1 = tok('--p-blue'), sf = tok('--surface');
      for (const p of pts) { ctx.fillStyle = p.c ? c1 : c0; ctx.strokeStyle = sf; ctx.lineWidth = 1; ctx.beginPath(); ctx.arc(X(p.x), Y(p.c), fs * 0.3, 0, 7); ctx.fill(); ctx.stroke(); }
      // ---- right: loss map with the path ----
      const R = { x0: half + pad + fs * 1.2, x1: w - pad, y0: pad, y1: topH - fs * 1.6 };
      const MX = v => R.x0 + (v - VW[0]) / (VW[1] - VW[0]) * (R.x1 - R.x0), MY = v => R.y0 + (VB[1] - v) / (VB[1] - VB[0]) * (R.y1 - R.y0);
      ctx.imageSmoothingEnabled = true; ctx.drawImage(buildHeat(R.x1 - R.x0, R.y1 - R.y0), R.x0, R.y0, R.x1 - R.x0, R.y1 - R.y0);
      ctx.strokeStyle = line; ctx.strokeRect(R.x0, R.y0, R.x1 - R.x0, R.y1 - R.y0);
      ctx.fillStyle = ink2; ctx.textAlign = 'center'; ctx.fillText('slope w', (R.x0 + R.x1) / 2, R.y1 + fs * 1.05);
      ctx.save(); ctx.translate(R.x0 - fs * 0.7, (R.y0 + R.y1) / 2); ctx.rotate(-Math.PI / 2); ctx.fillText('bias b', 0, 0); ctx.restore();
      ctx.save(); ctx.beginPath(); ctx.rect(R.x0, R.y0, R.x1 - R.x0, R.y1 - R.y0); ctx.clip();
      ctx.strokeStyle = ink; ctx.lineWidth = 1.4; ctx.beginPath();
      for (let j = 0; j <= k; j++) { const a = MX(path[j].w), c = MY(path[j].b); j ? ctx.lineTo(a, c) : ctx.moveTo(a, c); }
      ctx.stroke();
      for (let j = 0; j <= k; j++) { ctx.fillStyle = stepCol(j); ctx.strokeStyle = ink; ctx.lineWidth = 0.8; ctx.beginPath(); ctx.arc(MX(path[j].w), MY(path[j].b), j === k ? fs * 0.42 : fs * 0.26, 0, 7); ctx.fill(); ctx.stroke(); }
      const sx = MX(best.w), sy = MY(best.b), r = fs * 0.4; ctx.strokeStyle = ink; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(sx - r, sy - r); ctx.lineTo(sx + r, sy + r); ctx.moveTo(sx + r, sy - r); ctx.lineTo(sx - r, sy + r); ctx.stroke();
      ctx.restore();
      // ---- bottom: loss per step ----
      const B = { x0: pad + fs * 2.4, x1: w - pad - fs * 0.5, y0: topH + fs * 0.6, y1: h - fs * 1.5 };
      const L0 = path[0].L, BX = j => B.x0 + j / STEPS * (B.x1 - B.x0), BY = v => B.y1 - Math.min(v, L0) / L0 * (B.y1 - B.y0);
      ctx.strokeStyle = line; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(B.x0, B.y0); ctx.lineTo(B.x0, B.y1); ctx.lineTo(B.x1, B.y1); ctx.stroke();
      ctx.setLineDash([4, 4]); ctx.beginPath(); ctx.moveTo(B.x0, BY(best.loss)); ctx.lineTo(B.x1, BY(best.loss)); ctx.stroke(); ctx.setLineDash([]);
      ctx.fillStyle = ink2; ctx.textAlign = 'right'; ctx.fillText(L0.toFixed(2), B.x0 - 4, B.y0); ctx.fillText(best.loss.toFixed(2), B.x0 - 4, BY(best.loss) - fs * 0.5);
      ctx.textAlign = 'center'; [0, 10, 20, 30, 40].forEach(j => ctx.fillText(String(j), BX(j), B.y1 + fs * 0.9));
      ctx.textAlign = 'right'; ctx.fillText('log loss per step k', B.x1, B.y0 + fs * 1.2);
      ctx.strokeStyle = ink; ctx.lineWidth = 1.6; ctx.beginPath();
      for (let j = 0; j <= k; j++) { j ? ctx.lineTo(BX(j), BY(path[j].L)) : ctx.moveTo(BX(j), BY(path[j].L)); }
      ctx.stroke();
      for (let j = 0; j <= k; j++) { ctx.fillStyle = stepCol(j); ctx.strokeStyle = ink; ctx.lineWidth = 0.7; ctx.beginPath(); ctx.arc(BX(j), BY(path[j].L), fs * 0.28, 0, 7); ctx.fill(); ctx.stroke(); }
      $('[data-m=k]').textContent = k; $('[data-m=L]').textContent = cur.L.toFixed(3); $('[data-m=a]').textContent = (Math.round(1000 * cur.acc) / 10) + '%';
      $('[data-m=e]').textContent = eta.toFixed(1);
      $('[data-m=msg]').textContent = k === 0 ? `Start: w = ${W0}, b = ${B0}. The curve slopes the wrong way, so the loss is high (${cur.L.toFixed(2)}).`
        : k >= STEPS ? `After ${STEPS} steps: w = ${cur.w.toFixed(2)}, b = ${cur.b.toFixed(2)}, loss ${cur.L.toFixed(3)}. The minimum (cross) is ${best.loss.toFixed(3)} at w = ${best.w.toFixed(2)}, b = ${best.b.toFixed(2)}.`
        : `Step ${k}: w = ${cur.w.toFixed(2)}, b = ${cur.b.toFixed(2)}. Each step moves against the gradient (1/n)Σ(p − y)·(x, 1).`;
    }
    function compute() { path = lrPath(pts, W0, B0, eta, STEPS); }
    function stop() { clearInterval(timer); timer = 0; }
    function play() {
      stop();
      if (reduced()) { k = STEPS; draw(); return; }
      k = 0; draw();
      timer = setInterval(() => { if (!cv.offsetParent) { stop(); return; } k++; draw(); if (k >= STEPS) stop(); }, 260);
    }
    compute();
    rng.oninput = () => { eta = +rng.value; compute(); stop(); k = 0; draw(); };
    rng.onchange = () => play();
    $('[data-a=play]').onclick = play;
    $('[data-a=step]').onclick = () => { stop(); k = k >= STEPS ? 0 : k + 1; draw(); };
    $('[data-a=end]').onclick = () => { stop(); k = STEPS; draw(); };
    draw();
    const offTheme = G().onTheme ? G().onTheme(() => { heatKey = ''; draw(); }) : null;
    seen = whenSeen(el, play);   // play() jumps to the last step under reduced motion
    return { redraw: draw, onSlide: play, destroy() { offTheme && offTheme(); stop(); seen && seen.disconnect(); } };
  };
  /* ====================================================================
     c4knnwalk: one k-NN prediction, step by step (deck slides 89, 93, 99)
     data-pts = {"q":[x,y],"pts":[[x,y,class],...]} from tools/figures/fig47.py; box 0..10 x 0..6
     ==================================================================== */
  W.c4knnwalk = function (el) {
    const id = 'c4kw' + (++uid), XR = [0, 10], YR = [0, 6];
    let data = { q: [4.7, 3.4], pts: [] };
    try { data = JSON.parse(el.dataset.pts); } catch (_) { /* keep the empty set */ }
    const P = data.pts.map(p => ({ x: p[0], y: p[1], c: p[2] })), n = P.length;
    let q = data.q.slice(), k = 5, f = 0, timer = 0, seen = null, ord = [], dist = [], dmax = 1;
    el.innerHTML = `
      <div class="bench-h"><b>${(el.dataset.title || 'Animation').replace(/</g, '&lt;')}</b><span class="mini">click the plot, or focus it and use the arrow keys, to move the query</span></div>
      <div class="bench-b">
        <div class="panel"><canvas class="c4d-cv" tabindex="0" style="cursor:crosshair" aria-describedby="${id}-q" aria-label="Stored points of two classes, stars for class A and triangles for class B, and a query point. The animation draws the distance to every point, sorts the distances on a strip below the plot, circles the k nearest and shows their vote. Arrow keys move the query; hold Shift for bigger steps."></canvas></div>
        <div class="panel">
          <ol class="c4d-steps c4d-g2"><li>Measure distances</li><li>Sort the distances</li><li>Keep the <i>k</i> nearest</li><li>Majority vote</li></ol>
          <div class="ctl"><div class="r"><label for="${id}-k">neighbors <i>k</i></label><output data-m="kv"></output></div><input type="range" id="${id}-k" min="1" max="9" step="2" value="${k}"></div>
          <div class="btns"><button class="btn primary" data-a="play">Replay</button><button class="btn" data-a="step">Step</button><button class="btn" data-a="end">Jump to end</button></div>
          <div class="metrics"><div><b data-m="d">-</b><span>distances</span></div><div><b data-m="v">-</b><span>vote A : B</span></div><div><b data-m="p">-</b><span>prediction</span></div></div>
          <p class="c4d-msg" data-m="msg"></p>
          <p class="mini" id="${id}-q" data-m="q"></p>
        </div>
      </div>`;
    const cv = el.querySelector('canvas'), $ = s => el.querySelector(s), rng = $('input[type=range]'), lis = el.querySelectorAll('.c4d-steps li');
    // frames: 1..n one distance each, n+1 sorted, n+2..n+1+k one neighbor each, n+2+k the vote
    const FS = () => ({ dist: n, sort: n + 1, take: n + 1 + k, vote: n + 2 + k });
    function compute() {
      dist = P.map(p => Math.hypot(p.x - q[0], p.y - q[1]));
      ord = dist.map((d, i) => i).sort((a, b) => dist[a] - dist[b] || a - b);
      dmax = Math.max(...dist);
    }
    function stage() { const F = FS(); return f <= F.dist ? 0 : f <= F.sort ? 1 : f <= F.take ? 2 : 3; }
    function votes(m) { const v = [0, 0]; for (let j = 0; j < m; j++) v[P[ord[j]].c]++; return v; }
    function star(ctx, x, y, r) { ctx.beginPath(); for (let i = 0; i < 10; i++) { const a = -Math.PI / 2 + i * Math.PI / 5, rr = i % 2 ? r * 0.45 : r; ctx.lineTo(x + rr * Math.cos(a), y + rr * Math.sin(a)); } ctx.closePath(); }
    function tri(ctx, x, y, r) { ctx.beginPath(); ctx.moveTo(x, y - r); ctx.lineTo(x + r * 0.9, y + r * 0.6); ctx.lineTo(x - r * 0.9, y + r * 0.6); ctx.closePath(); }
    function lum(c) { const v = G().rgb(c).map(x => { x /= 255; return x <= 0.03928 ? x / 12.92 : Math.pow((x + 0.055) / 1.055, 2.4); }); return 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2]; }
    const contrast = (a, b) => { const x = lum(a), y = lum(b); return (Math.max(x, y) + 0.05) / (Math.min(x, y) + 0.05); };
    function goldInk() { const g = tok('--p-gold'), a = tok('--ink'), b = tok('--surface'); return contrast(a, g) >= contrast(b, g) ? a : b; }
    function draw() {
      if (!cv.offsetParent || !n) return;
      const g = G(), { ctx, w, h } = g.fit(cv, 1.6), ink = tok('--ink'), ink2 = tok('--ink-2'), line = tok('--line'), sf = tok('--surface'), font = tok('--ui') || 'sans-serif';
      const fs = Math.max(10, Math.min(13, w / 42)), F = FS(), st = stage(), CA = tok('--p-rose'), CB = tok('--p-blue'), GOLD = tok('--p-gold');
      ctx.clearRect(0, 0, w, h); ctx.font = `${fs}px ${font}`; ctx.textBaseline = 'middle';
      const stripH = fs * 4.2, A = { x0: 4, x1: w - 4, y0: 4, y1: h - stripH - fs * 0.6 };
      const s = Math.min((A.x1 - A.x0) / (XR[1] - XR[0]), (A.y1 - A.y0) / (YR[1] - YR[0]));
      const ox = A.x0 + ((A.x1 - A.x0) - s * (XR[1] - XR[0])) / 2, oy = A.y0 + ((A.y1 - A.y0) - s * (YR[1] - YR[0])) / 2;
      const X = v => ox + (v - XR[0]) * s, Y = v => oy + (YR[1] - v) * s;
      A.X = X; A.Y = Y; A.s = s; draw.A = A;
      ctx.strokeStyle = line; ctx.lineWidth = 1; ctx.strokeRect(X(XR[0]), Y(YR[1]), s * (XR[1] - XR[0]), s * (YR[1] - YR[0]));
      const qx = X(q[0]), qy = Y(q[1]), shown = Math.min(f, n), take = st >= 2 ? Math.min(f - F.sort, k) : 0;
      // distance lines (stage 1), faint once sorted
      if (st === 0 || st === 1) {
        ctx.lineWidth = 1.1;
        for (let i = 0; i < shown; i++) { ctx.strokeStyle = i === shown - 1 && st === 0 ? ink : line; ctx.globalAlpha = st === 1 ? 0.6 : 1; ctx.beginPath(); ctx.moveTo(qx, qy); ctx.lineTo(X(P[i].x), Y(P[i].y)); ctx.stroke(); }
        ctx.globalAlpha = 1;
        if (st === 0 && shown > 0) { const i = shown - 1; ctx.fillStyle = ink; ctx.textAlign = 'center'; ctx.fillText(dist[i].toFixed(2), (qx + X(P[i].x)) / 2, (qy + Y(P[i].y)) / 2 - fs * 0.6); }
      }
      // the neighborhood: a circle through the newest neighbor
      if (take > 0) {
        const R = dist[ord[take - 1]] * s;
        ctx.fillStyle = tok('--p-gold-soft'); ctx.globalAlpha = 0.6; ctx.beginPath(); ctx.arc(qx, qy, R, 0, 7); ctx.fill(); ctx.globalAlpha = 1;
        ctx.strokeStyle = GOLD; ctx.lineWidth = 2; ctx.setLineDash([6, 4]); ctx.beginPath(); ctx.arc(qx, qy, R, 0, 7); ctx.stroke(); ctx.setLineDash([]);
        ctx.lineWidth = 1.8;
        for (let j = 0; j < take; j++) { const p = P[ord[j]]; ctx.strokeStyle = p.c ? CB : CA; ctx.beginPath(); ctx.moveTo(qx, qy); ctx.lineTo(X(p.x), Y(p.y)); ctx.stroke(); }
      }
      const r = Math.max(6, fs * 0.62), rank = new Map(); for (let j = 0; j < take; j++) rank.set(ord[j], j + 1);
      P.forEach((p, i) => {
        const nb = rank.has(i), rr = nb ? r * 1.3 : r;
        ctx.fillStyle = p.c ? CB : CA; ctx.strokeStyle = nb ? ink : sf; ctx.lineWidth = nb ? 1.8 : 1.2;
        (p.c ? tri : star)(ctx, X(p.x), Y(p.y), rr); ctx.fill(); ctx.stroke();
        if (nb) { ctx.font = `700 ${fs * 0.9}px ${font}`; ctx.fillStyle = ink; ctx.textAlign = 'left'; ctx.strokeStyle = sf; ctx.lineWidth = 3; ctx.strokeText(String(rank.get(i)), X(p.x) + rr * 0.9, Y(p.y) - rr * 0.9); ctx.fillText(String(rank.get(i)), X(p.x) + rr * 0.9, Y(p.y) - rr * 0.9); ctx.font = `${fs}px ${font}`; }
      });
      // the query: gold "?" until the vote, then the winning class
      const v = votes(take), win = st === 3 ? (v[1] > v[0] ? 1 : 0) : -1, qs = fs * 0.75;
      ctx.fillStyle = win < 0 ? GOLD : win ? CB : CA; ctx.strokeStyle = ink; ctx.lineWidth = 1.6;
      ctx.beginPath(); ctx.rect(qx - qs, qy - qs, 2 * qs, 2 * qs); ctx.fill(); ctx.stroke();
      // the letter: --surface on the rose or blue winner (at least 4.6:1 in light and 7.3:1 in dark), and on the
      // gold "?" whichever of --ink and --surface contrasts more (ink in light, surface in dark)
      ctx.fillStyle = win < 0 ? goldInk() : sf; ctx.font = `700 ${fs * 1.05}px ${font}`; ctx.textAlign = 'center';
      ctx.fillText(win < 0 ? '?' : win ? 'B' : 'A', qx, qy + 1); ctx.font = `${fs}px ${font}`;
      // the sorted strip
      const S0 = { x0: fs * 0.8, x1: w - fs * 0.8, y: h - fs * 2.2 }, SX = d => S0.x0 + d / (dmax * 1.02) * (S0.x1 - S0.x0);
      ctx.strokeStyle = line; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(S0.x0, S0.y); ctx.lineTo(S0.x1, S0.y); ctx.stroke();
      ctx.fillStyle = ink2; ctx.textAlign = 'left'; ctx.fillText(st >= 1 ? 'distances, sorted from the query' : 'distances', S0.x0, h - fs * 0.6);
      ctx.textAlign = 'right'; ctx.fillText(dmax.toFixed(1), S0.x1, h - fs * 0.6);
      if (st >= 1) {
        for (let j = 0; j < n; j++) { const i = ord[j], p = P[i], nb = j < take, rr = nb ? r * 1.0 : r * 0.7; ctx.fillStyle = p.c ? CB : CA; ctx.strokeStyle = nb ? ink : sf; ctx.lineWidth = nb ? 1.4 : 1; (p.c ? tri : star)(ctx, SX(dist[i]), S0.y - (j % 2 ? rr * 1.1 : 0), rr); ctx.fill(); ctx.stroke(); }
        if (take > 0) { const cx = (SX(dist[ord[take - 1]]) + SX(take < n ? dist[ord[take]] : dist[ord[take - 1]])) / 2; ctx.strokeStyle = GOLD; ctx.lineWidth = 2.2; ctx.setLineDash([4, 3]); ctx.beginPath(); ctx.moveTo(cx, S0.y - fs * 1.9); ctx.lineTo(cx, S0.y + fs * 0.7); ctx.stroke(); ctx.setLineDash([]); ctx.fillStyle = ink; ctx.textAlign = 'left'; ctx.font = `700 ${fs}px ${font}`; ctx.fillText(`k = ${take}`, cx + 4, S0.y - fs * 1.5); ctx.font = `${fs}px ${font}`; }
      } else {
        for (let i = 0; i < shown; i++) { const p = P[i]; ctx.fillStyle = p.c ? CB : CA; ctx.strokeStyle = sf; ctx.lineWidth = 1; (p.c ? tri : star)(ctx, SX(dist[i]), S0.y, r * 0.7); ctx.fill(); ctx.stroke(); }
      }
      lis.forEach((li, j) => { li.className = f === 0 ? '' : j === st ? 'on' : j < st ? 'done' : ''; });
      $('[data-m=kv]').textContent = k;
      $('[data-m=q]').textContent = `Query at x = ${q[0].toFixed(2)}, y = ${q[1].toFixed(2)}.`;
      $('[data-m=d]').textContent = `${shown} / ${n}`;
      $('[data-m=v]').textContent = take ? `${v[0]} : ${v[1]}` : '-';
      $('[data-m=p]').textContent = win < 0 ? '?' : win ? 'class B' : 'class A';
      const dk = dist[ord[Math.max(take, 1) - 1]];
      $('[data-m=msg]').textContent = st === 0 ? `Distance ${shown} of ${n}. Every prediction measures every stored point.`
        : st === 1 ? `Sorted: nearest ${dist[ord[0]].toFixed(2)} away, farthest ${dmax.toFixed(2)}.`
        : st === 2 ? `Neighbor ${take} of ${k}, at distance ${dk.toFixed(2)}. Votes A ${v[0]} : B ${v[1]}.`
        : `${v[0]} of the ${k} nearest are A and ${v[1]} are B, so the query is class ${win ? 'B' : 'A'}.`;
    }
    function stop() { clearTimeout(timer); timer = 0; }
    function tick() {
      if (!cv.offsetParent) { stop(); return; }
      const F = FS(); if (f >= F.vote) { stop(); return; }
      f++; draw();
      timer = setTimeout(tick, f < F.dist ? 110 : f === F.dist ? 700 : f <= F.sort ? 900 : 650);
    }
    function play() { stop(); compute(); if (reduced()) { f = FS().vote; draw(); return; } f = 0; draw(); timer = setTimeout(tick, 400); }
    function end() { stop(); f = FS().vote; draw(); }
    compute(); f = FS().vote;
    rng.oninput = () => { k = +rng.value; compute(); end(); };
    $('[data-a=play]').onclick = play;
    $('[data-a=end]').onclick = end;
    $('[data-a=step]').onclick = () => {   // to the end of the next stage
      stop(); const F = FS();
      f = f >= F.vote ? 0 : [F.dist, F.sort, F.take, F.vote].find(e => e > f);
      draw();
    };
    // keyboard: arrows move the query by 0.25 (Shift: 1) inside the box, then show the finished prediction
    cv.addEventListener('keydown', e => {
      const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[e.key];
      if (!d) return;
      e.preventDefault(); e.stopPropagation();   // the arrows move the query, not the slides
      const st = e.shiftKey ? 1 : 0.25;
      q = [Math.min(XR[1], Math.max(XR[0], q[0] + d[0] * st)), Math.min(YR[1], Math.max(YR[0], q[1] + d[1] * st))];
      compute(); end();
    });
    cv.addEventListener('pointerdown', e => {
      const A = draw.A; if (!A || e.button > 0) return;
      const b = cv.getBoundingClientRect(), px = e.clientX - b.left, py = e.clientY - b.top;
      const x = XR[0] + (px - A.X(XR[0])) / A.s, y = YR[1] - (py - A.Y(YR[1])) / A.s;
      if (x < XR[0] || x > XR[1] || y < YR[0] || y > YR[1]) return;
      q = [x, y]; compute(); end();
    });
    draw();
    const offTheme = G().onTheme ? G().onTheme(draw) : null;
    seen = whenSeen(el, play);
    return { redraw: draw, onSlide: play, destroy() { offTheme && offTheme(); stop(); seen && seen.disconnect(); } };
  };
  /* ---------- c4dtscan: grow a tree greedily. At each node try every threshold of x1, then of x2,
     keep the split with the largest Gini gain, cut the box in two, and repeat in each impure child (depth 2). ---------- */
  W.c4dtscan = function (el) {
    const id = 'c4ds' + (++uid);
    let data = { x: [], y: [], c: [] };
    try { data = JSON.parse(el.dataset.pts); } catch (_) { /* keep the empty set */ }
    const n = data.x.length, X = [data.x, data.y], Y = data.c;           // Y[i] = 1: yes
    const gini = (a, b) => { const m = a + b; return m ? 1 - (a / m) ** 2 - (b / m) ** 2 : 0; };
    function cnt(idx) { let a = 0; idx.forEach(i => { a += Y[i]; }); return [a, idx.length - a]; }
    function cands(idx) {   // every midpoint of x1, then of x2, with its gain
      const out = [], [a, b] = cnt(idx), g0 = gini(a, b), m = idx.length;
      for (let j = 0; j < 2; j++) {
        const v = [...new Set(idx.map(i => X[j][i]))].sort((p, q) => p - q);
        for (let k = 0; k + 1 < v.length; k++) {
          const t = (v[k] + v[k + 1]) / 2, L = idx.filter(i => X[j][i] < t), R = idx.filter(i => X[j][i] >= t);
          const cl = cnt(L), cr = cnt(R);
          out.push({ j, t, gain: g0 - (L.length / m) * gini(cl[0], cl[1]) - (R.length / m) * gini(cr[0], cr[1]) });
        }
      }
      return out;
    }
    // the tree, built in the same order the animation shows it
    const nodes = [{ idx: [...Array(n).keys()], box: [0, 1, 0, 1], depth: 0 }], frames = [];
    for (let q = 0; q < nodes.length; q++) {
      const nd = nodes[q], [a, b] = cnt(nd.idx);
      if (nd.depth >= 2 || !a || !b) { nd.leaf = true; continue; }
      nd.c = cands(nd.idx);
      let bi = 0; nd.c.forEach((c, i) => { if (c.gain > nd.c[bi].gain + 1e-12) bi = i; });
      nd.best = bi; nd.j = nd.c[bi].j; nd.t = nd.c[bi].t;
      nd.c.forEach((c, i) => frames.push({ q, i, ph: 'scan' }));
      frames.push({ q, ph: 'best' }, { q, ph: 'split' });
      const [x0, x1, y0, y1] = nd.box, t = nd.t;
      const Lb = nd.j ? [x0, x1, y0, t] : [x0, t, y0, y1], Rb = nd.j ? [x0, x1, t, y1] : [t, x1, y0, y1];
      nd.kids = [nodes.length, nodes.length + 1];
      nodes.push({ idx: nd.idx.filter(i => X[nd.j][i] < t), box: Lb, depth: nd.depth + 1, side: nd.j ? 'below the cut' : 'left of the cut', sh: nd.j ? 'lower' : 'left' },
                 { idx: nd.idx.filter(i => X[nd.j][i] >= t), box: Rb, depth: nd.depth + 1, side: nd.j ? 'above the cut' : 'right of the cut', sh: nd.j ? 'upper' : 'right' });
    }
    const NF = frames.length, gmax = Math.max(1e-9, ...nodes.filter(d => d.c).flatMap(d => d.c.map(c => c.gain)));
    let f = NF, timer = 0, seen = null;
    el.innerHTML = `
      <div class="bench-h"><b>${(el.dataset.title || 'Animation').replace(/</g, '&lt;')}</b></div>
      <div class="bench-b">
        <div class="panel"><canvas class="c4d-cv" aria-label="Sixteen points of two classes in a square. The animation tries every vertical and every horizontal cut, draws the Gini gain of each as a bar below the square, keeps the cut with the tallest bar, and then repeats inside each mixed box."></canvas></div>
        <div class="panel">
          <ol class="c4d-steps"><li>Try every threshold of <i>x</i>₁</li><li>Try every threshold of <i>x</i>₂</li><li>Keep the split with the largest gain</li><li>Repeat inside each mixed box</li></ol>
          <div class="btns"><button class="btn primary" data-a="play">Replay</button><button class="btn" data-a="step">Step</button><button class="btn" data-a="end">Jump to end</button></div>
          <div class="metrics"><div><b data-m="t">-</b><span>splits tried</span></div><div><b data-m="g">-</b><span>best gain here</span></div><div><b data-m="l">-</b><span>leaves</span></div></div>
          <p class="c4d-msg c4ds-m" data-m="msg"></p>
        </div>
      </div>`;
    const cv = el.querySelector('canvas'), $ = s => el.querySelector(s), lis = el.querySelectorAll('.c4d-steps li');
    const fmt = v => v.toFixed(2), ft = v => String(+v.toFixed(3)), sub = j => j ? '₂' : '₁';
    function state() {   // which splits are done, which node is being scanned, how far
      const done = new Set(); let cur = null;
      for (let k = 0; k < f; k++) { const F = frames[k]; if (F.ph === 'split') done.add(F.q); cur = F; }
      return { done, cur };
    }
    function star(ctx, x, y, r) { ctx.beginPath(); for (let i = 0; i < 10; i++) { const a = -Math.PI / 2 + i * Math.PI / 5, rr = i % 2 ? r * 0.45 : r; ctx.lineTo(x + rr * Math.cos(a), y + rr * Math.sin(a)); } ctx.closePath(); }
    function draw() {
      if (!cv.offsetParent || !n) return;
      const g = G(), { ctx, w, h } = g.fit(cv, 1.4), ink = tok('--ink'), ink2 = tok('--ink-2'), line = tok('--line'), sf = tok('--surface'), font = tok('--ui') || 'sans-serif';
      const fs = Math.max(11, Math.min(16, w / 30)), CY = tok('--p-blue'), CN = tok('--p-rose'), GOLD = tok('--p-gold'), FC = [tok('--p-teal'), tok('--p-purple')];
      const soft = { 1: tok('--p-blue-soft'), 0: tok('--p-rose-soft') };
      ctx.clearRect(0, 0, w, h); ctx.font = `${fs}px ${font}`; ctx.textBaseline = 'middle';
      const stripH = fs * 6.2, side = Math.min(w - fs * 3, h - stripH - fs * 1.2), ox = (w - side) / 2, oy = fs * 0.4;
      const PX = v => ox + v * side, PY = v => oy + (1 - v) * side;
      const { done, cur } = state(), q = cur ? cur.q : -1, nd = q >= 0 ? nodes[q] : null;
      // finished leaves: tint each box by its majority, once its parent's split is done
      nodes.forEach((d, k) => {
        if (k === 0 || !done.has(nodes.findIndex(p => p.kids && p.kids.includes(k)))) return;
        if (!d.leaf && done.has(k)) return;
        const [a, b] = cnt(d.idx), [x0, x1, y0, y1] = d.box;
        ctx.fillStyle = soft[a >= b ? 1 : 0]; ctx.globalAlpha = d.leaf ? 0.9 : 0.45;
        ctx.fillRect(PX(x0), PY(y1), PX(x1) - PX(x0), PY(y0) - PY(y1)); ctx.globalAlpha = 1;
      });
      // the box being scanned
      if (nd && !done.has(q)) { const [x0, x1, y0, y1] = nd.box; ctx.strokeStyle = GOLD; ctx.lineWidth = 3; ctx.strokeRect(PX(x0) + 1.5, PY(y1) + 1.5, PX(x1) - PX(x0) - 3, PY(y0) - PY(y1) - 3); }
      ctx.strokeStyle = ink2; ctx.lineWidth = 1.2; ctx.strokeRect(PX(0), PY(1), side, side);
      // finished cuts
      ctx.lineWidth = 2.4; ctx.strokeStyle = ink;
      done.forEach(k => { const d = nodes[k], [x0, x1, y0, y1] = d.box; ctx.beginPath(); if (d.j) { ctx.moveTo(PX(x0), PY(d.t)); ctx.lineTo(PX(x1), PY(d.t)); } else { ctx.moveTo(PX(d.t), PY(y0)); ctx.lineTo(PX(d.t), PY(y1)); } ctx.stroke(); });
      // the candidate cut
      const ci = cur && cur.ph === 'scan' ? cur.i : cur && !done.has(q) ? nd.best : -1;
      if (ci >= 0) {
        const c = nd.c[ci], [x0, x1, y0, y1] = nd.box;
        ctx.strokeStyle = cur.ph === 'scan' ? FC[c.j] : GOLD; ctx.lineWidth = 2.6; ctx.setLineDash(cur.ph === 'scan' ? [6, 4] : []);
        ctx.beginPath(); if (c.j) { ctx.moveTo(PX(x0), PY(c.t)); ctx.lineTo(PX(x1), PY(c.t)); } else { ctx.moveTo(PX(c.t), PY(y0)); ctx.lineTo(PX(c.t), PY(y1)); } ctx.stroke(); ctx.setLineDash([]);
      }
      const r = Math.max(5.5, fs * 0.55);
      for (let i = 0; i < n; i++) {
        const x = PX(X[0][i]), y = PY(X[1][i]); ctx.strokeStyle = sf; ctx.lineWidth = 1.2;
        if (Y[i]) { ctx.fillStyle = CY; ctx.beginPath(); ctx.arc(x, y, r * 0.8, 0, 7); ctx.fill(); ctx.stroke(); }
        else { ctx.fillStyle = CN; star(ctx, x, y, r * 1.15); ctx.fill(); ctx.stroke(); }
      }
      ctx.fillStyle = ink2; ctx.textAlign = 'center'; ctx.fillText('x₁', ox + side / 2, oy + side + fs * 0.75);
      ctx.textAlign = 'right'; ctx.fillText('x₂', ox - fs * 0.4, oy + side / 2);
      // the gain strip for the node being scanned
      const S = { x0: fs * 0.6, x1: w - fs * 0.6, y: h - fs * 1.5, hh: fs * 3.6 };
      ctx.strokeStyle = line; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(S.x0, S.y); ctx.lineTo(S.x1, S.y); ctx.stroke();
      if (nd && nd.c) {
        const m = nd.c.length, bw = (S.x1 - S.x0) / m, upto = cur.ph === 'scan' ? cur.i : m - 1;
        let bi = -1;
        for (let i = 0; i <= upto; i++) {
          const c = nd.c[i], bh = Math.max(1, c.gain / gmax * S.hh);
          if (bi < 0 || c.gain > nd.c[bi].gain + 1e-12) bi = i;
          ctx.fillStyle = FC[c.j]; ctx.globalAlpha = i === upto && cur.ph === 'scan' ? 1 : 0.6;
          ctx.fillRect(S.x0 + i * bw + bw * 0.15, S.y - bh, bw * 0.7, bh); ctx.globalAlpha = 1;
        }
        if (bi >= 0) { const c = nd.c[bi], bh = Math.max(1, c.gain / gmax * S.hh); ctx.strokeStyle = GOLD; ctx.lineWidth = 2.4; ctx.strokeRect(S.x0 + bi * bw + bw * 0.05, S.y - bh - 2, bw * 0.9, bh + 2); }
        const m1 = nd.c.filter(c => !c.j).length;
        ctx.fillStyle = FC[0]; ctx.textAlign = 'left'; ctx.fillText('cuts on x₁', S.x0, S.y + fs * 0.85);
        ctx.fillStyle = FC[1]; ctx.fillText('cuts on x₂', S.x0 + m1 * bw, S.y + fs * 0.85);
        ctx.fillStyle = ink2; ctx.textAlign = 'right'; ctx.fillText('Gini gain', S.x1, S.y - S.hh - fs * 0.5);
      } else { ctx.fillStyle = ink2; ctx.textAlign = 'left'; ctx.fillText('Gini gain of each candidate cut', S.x0, S.y + fs * 0.85); }
      // panel
      const tried = frames.slice(0, f).filter(F => F.ph === 'scan').length;
      const nleaves = 1 + done.size;
      const stg = !cur ? -1 : q > 0 ? 3 : cur.ph === 'scan' ? nd.c[cur.i].j : 2;
      lis.forEach((li, j) => { li.className = stg < 0 ? '' : j === stg ? 'on' : j < stg ? 'done' : ''; });
      $('[data-m=t]').textContent = tried;
      let bestHere = '-';
      if (nd && nd.c) { const upto = cur.ph === 'scan' ? cur.i : nd.c.length - 1; bestHere = fmt(Math.max(...nd.c.slice(0, upto + 1).map(c => c.gain))); }
      $('[data-m=g]').textContent = bestHere;
      $('[data-m=l]').textContent = nleaves;
      const [a, b] = nd ? cnt(nd.idx) : cnt(nodes[0].idx);
      let msg;
      if (!cur) msg = `${n} points, ${a} yes and ${b} no, all in one box. Which single cut separates them best?`;
      else if (cur.ph === 'scan') { const c = nd.c[cur.i]; msg = `${q ? 'Inside the box ' + nd.side + ': ' : ''}x${sub(c.j)} < ${ft(c.t)} gives a gain of ${fmt(c.gain)}.`; }
      else if (cur.ph === 'best') { const c = nd.c[nd.best]; msg = `Best of ${nd.c.length} cuts: x${sub(c.j)} < ${ft(c.t)}, gain ${fmt(c.gain)}.`; }
      else {
        const k0 = nodes[nd.kids[0]], k1 = nodes[nd.kids[1]], c0 = cnt(k0.idx), c1 = cnt(k1.idx);
        msg = `Split: ${k0.side}, ${c0[0]} yes and ${c0[1]} no; ${k1.side.replace(' the cut', ' it')}, ${c1[0]} yes and ${c1[1]} no.`;
        if (f === NF) { const pure = nodes.filter(d => d.leaf && Math.min(...cnt(d.idx)) === 0).length; msg += ` Done: ${nleaves} leaves${pure === nleaves ? ', all pure' : ''}.`; }
        else { const nx = frames[f]; if (nx && nx.q !== q) { const pk = nd.kids.filter(k => nodes[k].leaf); if (pk.length) msg += ` The ${nodes[pk[0]].sh} box is pure: a leaf.`; } }
      }
      $('[data-m=msg]').textContent = msg;
    }
    function stop() { clearTimeout(timer); timer = 0; }
    function tick() {
      if (!cv.offsetParent) { stop(); return; }
      if (f >= NF) { stop(); return; }
      f++; draw();
      const F = frames[f - 1];
      timer = setTimeout(tick, F.ph === 'scan' ? 150 : 1300);
    }
    function play() { stop(); if (reduced()) { f = NF; draw(); return; } f = 0; draw(); timer = setTimeout(tick, 900); }
    function end() { stop(); f = NF; draw(); }
    $('[data-a=play]').onclick = play;
    $('[data-a=end]').onclick = end;
    $('[data-a=step]').onclick = () => {   // to the end of the next phase: x1 scan, x2 scan, best, split
      stop();
      if (f >= NF) { f = 0; draw(); return; }
      let k = f; const key = F => F.q + ':' + (F.ph === 'scan' ? 's' + nodes[F.q].c[F.i].j : F.ph), k0 = key(frames[k]);
      while (k + 1 < NF && key(frames[k + 1]) === k0) k++;
      f = k + 1; draw();
    };
    draw();
    const offTheme = G().onTheme ? G().onTheme(draw) : null;
    seen = whenSeen(el, play);
    return { redraw: draw, onSlide: play, destroy() { offTheme && offTheme(); stop(); seen && seen.disconnect(); } };
  };
  /* ---------- c4bagwalk: draw a bootstrap sample of N = 10 rows one draw at a time. Repeats are counted, the rows never
     drawn become out-of-bag. "New sample" draws again and keeps a running average of the share of distinct rows; the strip
     at the bottom (samples -> trees -> vote) grows by one column per sample. Fixed canvas aspect, so a fixed height. ---------- */
  function mulberry(a) { return function () { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
  function bootDraws(n, s) { const r = mulberry(1009 + 7919 * s); return Array.from({ length: n }, () => Math.floor(r() * n)); }
  W.c4bagwalk = function (el) {
    const N = 10;
    let sample = 0, draws = bootDraws(N, 0), f = N, timer = 0, seen = null;
    const hist = [new Set(draws).size];
    el.innerHTML = `
      <div class="bench-h"><b>${(el.dataset.title || 'Animation').replace(/</g, '&lt;')}</b><span class="mini">every draw can pick any of the ${N} rows</span></div>
      <div class="bench-b">
        <div class="panel"><canvas class="c4d-cv" aria-label="Ten numbered training rows on top and the ten slots of a bootstrap sample below. Each draw picks one row at random, with replacement, and copies it into the next slot. Rows drawn more than once get a count; rows never drawn are marked out-of-bag. A strip at the bottom shows every sample drawn so far, the tree grown on it, and the vote or average that combines the trees."></canvas></div>
        <div class="panel">
          <div class="btns"><button class="btn primary" data-a="play">Replay</button><button class="btn" data-a="step">Step</button><button class="btn" data-a="new">New sample</button></div>
          <div class="metrics"><div><b data-m="d">-</b><span>draws</span></div><div><b data-m="u">-</b><span>distinct rows</span></div><div><b data-m="a">-</b><span data-m="al">average</span></div></div>
          <p class="c4d-msg" data-m="msg" style="min-height:7em"></p>
        </div>
      </div>`;
    const cv = el.querySelector('canvas'), $ = s => el.querySelector(s);
    function rr(ctx, x, y, w, h, r) { ctx.beginPath(); ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r); ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath(); }
    function arrowTo(ctx, x1, y1, x2, y2, col, lw) {
      const a = Math.atan2(y2 - y1, x2 - x1), hl = 5 + lw * 1.5;
      ctx.strokeStyle = col; ctx.fillStyle = col; ctx.lineWidth = lw;
      ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2 - hl * 0.8 * Math.cos(a), y2 - hl * 0.8 * Math.sin(a)); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(x2, y2); ctx.lineTo(x2 - hl * Math.cos(a - 0.45), y2 - hl * Math.sin(a - 0.45)); ctx.lineTo(x2 - hl * Math.cos(a + 0.45), y2 - hl * Math.sin(a + 0.45)); ctx.closePath(); ctx.fill();
    }
    function tree(ctx, x, y, s, col, faded) {   // a small tree glyph: root, two children, four leaves (y = top)
      const L = [[x, y], [x - s * 0.5, y + s * 0.55], [x + s * 0.5, y + s * 0.55]];
      const leaves = [[x - s * 0.78, y + s * 1.1], [x - s * 0.22, y + s * 1.1], [x + s * 0.22, y + s * 1.1], [x + s * 0.78, y + s * 1.1]];
      ctx.globalAlpha = faded ? 0.35 : 1; ctx.strokeStyle = col; ctx.lineWidth = 1.4; if (faded) ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(L[0][0], L[0][1]); ctx.lineTo(L[1][0], L[1][1]); ctx.moveTo(L[0][0], L[0][1]); ctx.lineTo(L[2][0], L[2][1]);
      ctx.moveTo(L[1][0], L[1][1]); ctx.lineTo(leaves[0][0], leaves[0][1]); ctx.moveTo(L[1][0], L[1][1]); ctx.lineTo(leaves[1][0], leaves[1][1]);
      ctx.moveTo(L[2][0], L[2][1]); ctx.lineTo(leaves[2][0], leaves[2][1]); ctx.moveTo(L[2][0], L[2][1]); ctx.lineTo(leaves[3][0], leaves[3][1]);
      ctx.stroke(); ctx.setLineDash([]);
      ctx.fillStyle = col;
      for (const [px, py] of L.concat(leaves)) { ctx.beginPath(); ctx.arc(px, py, Math.max(2, s * 0.13), 0, 2 * Math.PI); ctx.fill(); }
      ctx.globalAlpha = 1;
    }
    function draw() {
      if (!cv.offsetParent) return;
      const g = G(), { ctx, w, h } = g.fit(cv, 1.7), ink = tok('--ink'), ink2 = tok('--ink-2'), line = tok('--line'), font = tok('--ui') || 'sans-serif';
      const BL = tok('--p-blue'), BLs = tok('--p-blue-soft'), GO = tok('--p-gold'), GOs = tok('--p-gold-soft'), SL = tok('--p-slate'), GR = tok('--p-green');
      ctx.clearRect(0, 0, w, h);
      const cell = w / (N + 0.4), sz = Math.min(cell * 0.84, h * 0.17), x0 = (w - N * cell) / 2, fs = Math.max(11, Math.min(16, sz * 0.38));
      // rows stacked from the top in units of the box size: training rows, the sample, then the strip
      const yT = fs * 1.3, yB = yT + sz * 1.2 + fs * 3.5, cx = i => x0 + (i + 0.5) * cell;
      const cnt = new Array(N).fill(0); for (let j = 0; j < f; j++) cnt[draws[j]]++;
      const cur = f > 0 && f < N + 1 ? f - 1 : -1, done = f >= N;
      // the line from the current row to its slot
      if (cur >= 0 && !done) {
        ctx.strokeStyle = GO; ctx.lineWidth = 2.2; ctx.setLineDash([5, 4]);
        ctx.beginPath(); ctx.moveTo(cx(draws[cur]), yT + sz * 1.08); ctx.lineTo(cx(cur), yB + sz * 0.3); ctx.stroke(); ctx.setLineDash([]);
      }
      ctx.textBaseline = 'middle'; ctx.textAlign = 'left'; ctx.font = `${fs}px ${font}`;
      for (const [t, y] of [['training set: 10 rows', yT - sz * 0.15 - fs * 0.2], ['bootstrap sample: 10 draws with replacement', yB - sz * 0.15 - fs * 0.2]]) {
        const tw = ctx.measureText(t).width; ctx.fillStyle = tok('--surface'); ctx.fillRect(x0 + cell * 0.1 - 3, y - fs * 0.7, tw + 6, fs * 1.4);
        ctx.fillStyle = ink2; ctx.fillText(t, x0 + cell * 0.1, y);
      }
      for (let i = 0; i < N; i++) {   // the training rows
        const x = cx(i) - sz / 2, y = yT + sz * 0.3, oob = done && !cnt[i];
        rr(ctx, x, y, sz, sz * 0.72, sz * 0.14);
        ctx.fillStyle = cnt[i] ? BLs : tok('--surface'); ctx.fill();
        ctx.lineWidth = cur >= 0 && !done && draws[cur] === i ? 3 : 1.4; ctx.strokeStyle = cur >= 0 && !done && draws[cur] === i ? GO : cnt[i] ? BL : SL;
        if (oob) ctx.setLineDash([4, 3]); ctx.stroke(); ctx.setLineDash([]);
        ctx.globalAlpha = oob ? 0.55 : 1; ctx.fillStyle = ink; ctx.textAlign = 'center'; ctx.font = `700 ${fs}px ${font}`;
        ctx.fillText(String(i + 1), cx(i), y + sz * 0.36); ctx.globalAlpha = 1;
        if (cnt[i] > 1) { ctx.fillStyle = BL; ctx.font = `700 ${fs * 0.86}px ${font}`; ctx.fillText('×' + cnt[i], cx(i), y + sz * 0.72 + fs * 0.75); }
        if (oob) { ctx.fillStyle = SL; ctx.font = `${fs * 0.78}px ${font}`; ctx.fillText('out', cx(i), y + sz * 0.72 + fs * 0.7); ctx.fillText('of bag', cx(i), y + sz * 0.72 + fs * 1.6); }
      }
      for (let j = 0; j < N; j++) {   // the slots of the sample
        const x = cx(j) - sz / 2, y = yB + sz * 0.3; rr(ctx, x, y, sz, sz * 0.72, sz * 0.14);
        const filled = j < f;
        ctx.fillStyle = filled ? BLs : tok('--sunk'); ctx.fill();
        ctx.lineWidth = j === cur && !done ? 3 : 1.2; ctx.strokeStyle = j === cur && !done ? GO : filled ? BL : line; ctx.stroke();
        if (filled) { ctx.fillStyle = ink; ctx.textAlign = 'center'; ctx.font = `700 ${fs}px ${font}`; ctx.fillText(String(draws[j] + 1), cx(j), y + sz * 0.36); }
      }
      // the strip: every sample drawn so far -> its tree -> one vote (it grows by one column per New sample)
      const ySep = yB + sz * 1.02 + fs * 0.5, yS = ySep + fs * 0.6, sh = Math.max(18, fs * 1.75), sfs = Math.max(10, fs * 0.9);
      const vw = Math.min(w * 0.2, 118), vx = w - vw - 2, xL = x0, room = vx - xL - 14, colW = Math.min(cell * 1.45, room / 6), maxC = Math.max(1, Math.floor(room / colW));
      const yTr = yS + sh + fs * 1.0, ts = Math.max(8, Math.min(colW * 0.52, (h - yTr - fs * 1.4) / 1.12)), yTb = yTr + ts * 1.1, yBus = Math.min(h - 3, yTb + fs * 0.9);
      ctx.strokeStyle = line; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x0, ySep); ctx.lineTo(w - 2, ySep); ctx.stroke();
      const nS = hist.length, first = nS > maxC ? nS - maxC + 1 : 0, off = first ? 1 : 0, lab = colW >= 64, nT = done ? nS : nS - 1;
      if (nT > 0) {   // the bus that carries every grown tree's prediction to the vote
        const xa = xL + (Math.max(first, 0) - first + off + 0.5) * colW - (first ? colW * 0.5 : 0);
        ctx.strokeStyle = SL; ctx.lineWidth = 1.3; ctx.beginPath(); ctx.moveTo(xa, yBus); ctx.lineTo(vx - 6, yBus); ctx.stroke();
        arrowTo(ctx, vx - 14, yBus, vx - 1, yBus, SL, 1.3);
      }
      for (let k = first; k < nS; k++) {
        const c = xL + (k - first + off + 0.5) * colW, isCur = k === nS - 1, grown = !isCur || done, bw = colW * 0.88;
        rr(ctx, c - bw / 2, yS, bw, sh, 5); ctx.fillStyle = BLs; ctx.fill(); ctx.lineWidth = isCur && !done ? 2.2 : 1.2; ctx.strokeStyle = isCur && !done ? GO : BL; ctx.stroke();
        ctx.fillStyle = ink; ctx.textAlign = 'center'; ctx.font = `700 ${sfs}px ${font}`; ctx.fillText(lab ? `sample ${k + 1}` : `#${k + 1}`, c, yS + sh / 2 + 1);
        arrowTo(ctx, c, yS + sh + 2, c, yTr - Math.max(2, ts * 0.13) - 2, grown ? SL : line, 1.3);
        tree(ctx, c, yTr, ts, GR, !grown);
        if (grown) { ctx.strokeStyle = SL; ctx.lineWidth = 1.3; ctx.beginPath(); ctx.moveTo(c, yTb + ts * 0.2); ctx.lineTo(c, yBus); ctx.stroke(); }
      }
      if (first > 0) { ctx.fillStyle = ink2; ctx.textAlign = 'center'; ctx.font = `700 ${sfs}px ${font}`; ctx.fillText(`+${first}`, xL + colW / 2, yS + sh / 2 + 1); ctx.font = `${sfs}px ${font}`; ctx.fillText('earlier', xL + colW / 2, yTr + ts * 0.55); }
      const vh = Math.max(sh * 2.1, sfs * 3.2), vy = Math.min(yBus, h - vh / 2 - 2);
      rr(ctx, vx, vy - vh / 2, vw, vh, 7); ctx.fillStyle = GOs; ctx.fill(); ctx.strokeStyle = GO; ctx.lineWidth = 1.6; ctx.stroke();
      ctx.fillStyle = ink; ctx.textAlign = 'center'; ctx.font = `700 ${sfs}px ${font}`;
      ctx.fillText('vote or average', vx + vw / 2, vy - sfs * 0.65);
      ctx.font = `${sfs}px ${font}`; ctx.fillText(nT === 1 ? 'of 1 tree' : `of ${nT} trees`, vx + vw / 2, vy + sfs * 0.75);
      const u = cnt.filter(c => c > 0).length;
      $('[data-m=d]').textContent = `${Math.min(f, N)} / ${N}`;
      $('[data-m=u]').textContent = f ? String(u) : '-';
      const avg = hist.reduce((a, b) => a + b, 0) / hist.length / N;
      $('[data-m=a]').textContent = Math.round(avg * 100) + '%';
      $('[data-m=al]').textContent = hist.length === 1 ? 'distinct, 1 sample' : `distinct, ${hist.length} samples`;
      const dj = cur >= 0 && !done ? draws[cur] : -1, before = dj >= 0 ? draws.slice(0, cur).filter(v => v === dj).length : 0;
      $('[data-m=msg]').textContent = f === 0 ? `Ten rows in the training set. The bootstrap draws ${N} times, and every draw can pick any row again.`
        : !done ? `Draw ${f}: row ${dj + 1}${before ? `, drawn ${before === 1 ? 'once' : before + ' times'} before. Repeats are allowed.` : ', new to this sample.'}`
        : `Rows never drawn are this tree's out-of-bag rows. New sample adds one more tree to the strip.`;
    }
    function stop() { clearTimeout(timer); timer = 0; }
    function tick() { if (!cv.offsetParent) { stop(); return; } if (f >= N) { stop(); return; } f++; draw(); timer = setTimeout(tick, f >= N ? 0 : 750); }
    function play() { stop(); if (reduced()) { f = N; draw(); return; } f = 0; draw(); timer = setTimeout(tick, 600); }
    $('[data-a=play]').onclick = play;
    $('[data-a=step]').onclick = () => { stop(); f = f >= N ? 0 : f + 1; draw(); };
    $('[data-a=new]').onclick = () => { stop(); sample++; draws = bootDraws(N, sample); hist.push(new Set(draws).size); play(); };
    draw();
    const offTheme = G().onTheme ? G().onTheme(draw) : null;
    seen = whenSeen(el, play);
    return { redraw: draw, onSlide: play, destroy() { offTheme && offTheme(); stop(); seen && seen.disconnect(); } };
  };
  /* ---------- c4svmlift: points inside a ring cannot be split by a line. Lift every point to z = x1^2 + x2^2 (3D view),
     a flat plane z = c separates the classes, and back in the plane the cut is the circle x1^2 + x2^2 = c. ---------- */
  function ringData() {
    const r = mulberry(4101), pts = [];
    for (let i = 0; i < 12; i++) { const t = r() * 2 * Math.PI, d = 0.25 + 0.65 * Math.sqrt(r()); pts.push([d * Math.cos(t), d * Math.sin(t), 0]); }
    for (let i = 0; i < 18; i++) { const t = (i + 0.4 * r()) / 18 * 2 * Math.PI, d = 1.45 + 0.5 * r(); pts.push([d * Math.cos(t), d * Math.sin(t), 1]); }
    return pts;
  }
  W.c4svmlift = function (el) {
    const PTS = ringData(), KZ = 0.5, E = 2.2;
    const rIn = Math.max(...PTS.filter(p => !p[2]).map(p => p[0] * p[0] + p[1] * p[1])), rOut = Math.min(...PTS.filter(p => p[2]).map(p => p[0] * p[0] + p[1] * p[1]));
    const CC = (rIn + rOut) / 2;
    const ST = [{ L: 0, e: 90, a: 0, P: 0, C: 0 }, { L: 1, e: 24, a: 28, P: 0, C: 0 }, { L: 1, e: 24, a: 28, P: 1, C: 1 }, { L: 0, e: 90, a: 0, P: 0, C: 1 }];
    const MSG = [`${PTS.length} points in the plane: class A in the middle, class B in a ring around it. No straight line separates them.`,
      'Add a third feature, z = x₁² + x₂². Every point rises to its squared distance from the center: class A stays low, the ring goes high.',
      `A flat plane, z = ${CC.toFixed(2)}, now separates the two classes. In the new feature space the boundary is linear.`,
      `Back in the plane, the cut through the bowl is the circle x₁² + x₂² = ${CC.toFixed(2)}: a curved boundary in the original features.`];
    let st = 0, cur = Object.assign({}, ST[0]), from = cur, to = cur, t0 = 0, raf = 0, timer = 0, seen = null;
    el.innerHTML = `
      <div class="bench-h"><b>${(el.dataset.title || 'Animation').replace(/</g, '&lt;')}</b><span class="mini">one extra feature turns a circle into a plane</span></div>
      <div class="bench-b">
        <div class="panel"><canvas class="c4d-cv" aria-label="Points of class A inside a ring of class B points. The animation lifts every point to the height x1 squared plus x2 squared, shows a flat plane that separates the low points from the high ones, then drops the points back: the plane's cut is a circle around class A."></canvas></div>
        <div class="panel">
          <div class="btns"><button class="btn primary" data-a="play">Replay</button><button class="btn" data-a="prev">Previous</button><button class="btn" data-a="next">Next</button></div>
          <div class="metrics"><div><b data-m="s">-</b><span>step</span></div><div><b data-m="f">-</b><span>features</span></div><div><b data-m="b">-</b><span>boundary</span></div></div>
          <p class="c4d-msg" data-m="msg" style="min-height:7.4em"></p>
        </div>
      </div>`;
    const cv = el.querySelector('canvas'), $ = s => el.querySelector(s);
    const lerp = (a, b, t) => a + (b - a) * t;
    function shape(ctx, x, y, c, r, A, B) {
      ctx.beginPath();
      if (c) { ctx.moveTo(x, y - r); ctx.lineTo(x + r * 0.9, y + r * 0.62); ctx.lineTo(x - r * 0.9, y + r * 0.62); }
      else for (let i = 0; i < 10; i++) { const rr = i % 2 ? r * 0.52 : r * 1.15, t = -Math.PI / 2 + i * Math.PI / 5; ctx[i ? 'lineTo' : 'moveTo'](x + rr * Math.cos(t), y + rr * Math.sin(t)); }
      ctx.closePath(); ctx.fillStyle = c ? B : A; ctx.fill(); ctx.lineWidth = 0.9; ctx.strokeStyle = tok('--surface'); ctx.stroke();
    }
    function draw() {
      if (!cv.offsetParent) return;
      const g = G(), { ctx, w, h } = g.fit(cv, 1.55), font = tok('--ui') || 'sans-serif', ink = tok('--ink'), ink2 = tok('--ink-2'), line = tok('--line');
      const A = tok('--p-rose'), B = tok('--p-blue'), GO = tok('--p-gold'), GOs = tok('--p-gold-soft');
      ctx.clearRect(0, 0, w, h);
      const { L, e, a, P, C } = cur, ce = Math.cos(e * Math.PI / 180), se = Math.sin(e * Math.PI / 180), ca = Math.cos(a * Math.PI / 180), sa = Math.sin(a * Math.PI / 180);
      const S = Math.min(w / 6.3, h / 4.75), zTop = 4 * KZ * L, cx = w / 2, cy = h / 2 + S * zTop * ce / 2 - S * 0.05;
      const pr = (x, y, z) => { const xr = x * ca - y * sa, yr = x * sa + y * ca; return [cx + S * xr, cy - S * (yr * se + z * ce), -yr * ce + z * se]; };
      const poly = (pts, close) => { ctx.beginPath(); pts.forEach((p, i) => { const q = pr(...p); ctx[i ? 'lineTo' : 'moveTo'](q[0], q[1]); }); if (close) ctx.closePath(); };
      const circ = (r, z) => Array.from({ length: 73 }, (_, i) => [r * Math.cos(i / 72 * 2 * Math.PI), r * Math.sin(i / 72 * 2 * Math.PI), z]);
      // the base plane z = 0
      poly([[-E, -E, 0], [E, -E, 0], [E, E, 0], [-E, E, 0]], true); ctx.fillStyle = tok('--sunk'); ctx.fill(); ctx.strokeStyle = line; ctx.lineWidth = 1.2; ctx.stroke();
      ctx.font = `${Math.max(11, S * 0.15)}px ${font}`; ctx.fillStyle = ink2; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
      let q = pr(E + 0.25, 0, 0); ctx.fillText('x₁', q[0], q[1]); q = pr(0, E + 0.25, 0); ctx.fillText('x₂', q[0], q[1]);
      // the bowl z = x1^2 + x2^2, as rings
      if (L > 0.02) {
        ctx.strokeStyle = ink2; ctx.lineWidth = 1; ctx.globalAlpha = 0.35 * L;
        for (const r of [0.5, 1, 1.5, 2]) { poly(circ(r, KZ * r * r * L)); ctx.stroke(); }
        for (let k = 0; k < 8; k++) { const t = k / 8 * 2 * Math.PI; poly(Array.from({ length: 21 }, (_, i) => { const r = i / 10; return [r * Math.cos(t), r * Math.sin(t), KZ * r * r * L]; })); ctx.stroke(); }
        ctx.globalAlpha = 1;
        // the z axis
        const z0 = pr(-E, -E, 0), z1 = pr(-E, -E, zTop + 0.3); ctx.strokeStyle = ink2; ctx.lineWidth = 1.2; ctx.beginPath(); ctx.moveTo(z0[0], z0[1]); ctx.lineTo(z1[0], z1[1]); ctx.stroke();
        ctx.globalAlpha = Math.min(1, L * 1.5); ctx.textAlign = 'left'; ctx.fillStyle = ink2; ctx.fillText('z = x₁² + x₂²', z1[0] + 6, z1[1]); ctx.globalAlpha = 1;
      }
      const pts = PTS.map(p => { const z = KZ * (p[0] * p[0] + p[1] * p[1]) * L; return { p, z, s: pr(p[0], p[1], z) }; });
      const below = pts.filter(o => o.z < KZ * CC * L), above = pts.filter(o => o.z >= KZ * CC * L);
      const dots = arr => arr.sort((m, n) => m.s[2] - n.s[2]).forEach(o => {
        if (L > 0.02) { const b = pr(o.p[0], o.p[1], 0); ctx.strokeStyle = line; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(b[0], b[1]); ctx.lineTo(o.s[0], o.s[1]); ctx.stroke(); }
        shape(ctx, o.s[0], o.s[1], o.p[2], Math.max(4, S * 0.075), A, B);
      });
      dots(below);
      if (P > 0.01) {   // the separating plane z = c
        const zc = KZ * CC * L; ctx.globalAlpha = 0.5 * P; poly([[-E, -E, zc], [E, -E, zc], [E, E, zc], [-E, E, zc]], true); ctx.fillStyle = GOs; ctx.fill();
        ctx.globalAlpha = P; ctx.strokeStyle = GO; ctx.lineWidth = 1.6; ctx.stroke(); ctx.globalAlpha = 1;
      }
      if (C > 0.01) {   // the cut: a circle of radius sqrt(c) at the plane's height
        ctx.globalAlpha = C; poly(circ(Math.sqrt(CC), KZ * CC * L)); ctx.strokeStyle = GO; ctx.lineWidth = 3.2; ctx.stroke(); ctx.globalAlpha = 1;
      }
      dots(above);
      $('[data-m=s]').textContent = `${st + 1} / 4`;
      $('[data-m=f]').textContent = st === 1 || st === 2 ? '3' : '2';
      $('[data-m=b]').textContent = ['none', 'none', 'plane', 'circle'][st];
      $('[data-m=msg]').textContent = MSG[st];
    }
    function stopAnim() { cancelAnimationFrame(raf); raf = 0; }
    function stopAll() { stopAnim(); clearTimeout(timer); timer = 0; }
    function go(k, instant) {
      st = Math.max(0, Math.min(3, k)); stopAnim();
      if (instant || reduced() || !cv.offsetParent) { cur = Object.assign({}, ST[st]); draw(); return; }
      from = Object.assign({}, cur); to = ST[st]; t0 = performance.now();
      const frame = now => {
        const t = Math.min(1, (now - t0) / 1300), k2 = t * t * (3 - 2 * t);
        for (const key of Object.keys(to)) cur[key] = lerp(from[key], to[key], k2);
        draw(); if (t < 1 && cv.offsetParent) raf = requestAnimationFrame(frame); else { raf = 0; cur = Object.assign({}, to); draw(); }
      };
      raf = requestAnimationFrame(frame);
    }
    function play() {
      stopAll(); if (reduced()) { go(3, true); return; }
      go(0, true);
      const chain = k => { if (k > 3 || !cv.offsetParent) return; timer = setTimeout(() => { go(k); chain(k + 1); }, k === 1 ? 1500 : 2900); };
      chain(1);
    }
    $('[data-a=play]').onclick = play;
    $('[data-a=prev]').onclick = () => { clearTimeout(timer); go(st - 1); };
    $('[data-a=next]').onclick = () => { clearTimeout(timer); go(st + 1); };
    draw();
    const offTheme = G().onTheme ? G().onTheme(draw) : null;
    seen = whenSeen(el, play);
    return { redraw: draw, onSlide: play, destroy() { offTheme && offTheme(); stopAll(); seen && seen.disconnect(); } };
  };
  /* ---------- c4nbwalk: naive Bayes on the deck's ten-day table (slides 174-176). Choose a day; the steps show the priors,
     the matching share of each class for the weather and for the wind, the two scores and the normalized posteriors.
     Laplace smoothing adds 1 to every count (3 weather values, 2 wind values). ---------- */
  const TEN = [['Sunny', 'Weak', 'No'], ['Sunny', 'Strong', 'No'], ['Sunny', 'Weak', 'Yes'], ['Overcast', 'Weak', 'Yes'], ['Overcast', 'Strong', 'Yes'],
    ['Rain', 'Weak', 'Yes'], ['Rain', 'Strong', 'No'], ['Rain', 'Weak', 'Yes'], ['Sunny', 'Strong', 'No'], ['Overcast', 'Weak', 'Yes']];
  function nbTen(wq, dq, lap) {
    const a = lap ? 1 : 0, r = {};
    for (const c of ['Yes', 'No']) {
      const rows = TEN.filter(t => t[2] === c), n = rows.length, kw = rows.filter(t => t[0] === wq).length, kd = rows.filter(t => t[1] === dq).length;
      const pw = (kw + a) / (n + 3 * a), pd = (kd + a) / (n + 2 * a);
      r[c] = { n, kw, kd, pw, pd, pr: n / TEN.length, s: n / TEN.length * pw * pd, fw: `${kw + a}/${n + 3 * a}`, fd: `${kd + a}/${n + 2 * a}` };
    }
    const t = r.Yes.s + r.No.s; r.Yes.post = r.Yes.s / t; r.No.post = r.No.s / t;
    return r;
  }
  W.c4dlib.nbTen = nbTen;
  W.c4nbwalk = function (el) {
    const NS = 6;
    let wq = 'Sunny', dq = 'Strong', lap = false, st = NS - 1, timer = 0, seen = null;
    const seg = (key, vals) => vals.map(v => `<button type="button" class="btn" data-${key}="${v}">${v}</button>`).join('');
    el.innerHTML = `
      <div class="bench-h"><b>${(el.dataset.title || 'Animation').replace(/</g, '&lt;')}</b><span class="mini">the deck's ten days: weather, wind, play?</span></div>
      <div class="bench-b">
        <div class="panel"><canvas class="c4d-cv" aria-label="The ten-day table on the left, with rows colored by Play Yes or No and the cells that match the chosen day outlined. On the right, for each class: the prior, the share of days that match the weather, the share that match the wind, the score, and the posterior as a bar."></canvas></div>
        <div class="panel">
          <div class="c4d-seg"><span>day</span>${seg('w', ['Sunny', 'Overcast', 'Rain'])}<i class="c4d-sp"></i>${seg('d', ['Weak', 'Strong'])}</div>
          <label class="chk"><input type="checkbox"> Laplace smoothing (add 1 to every count)</label>
          <div class="btns"><button class="btn primary" data-a="play">Replay</button><button class="btn" data-a="prev">Previous</button><button class="btn" data-a="next">Next</button></div>
          <div class="metrics"><div><b data-m="s">-</b><span>step</span></div><div><b data-m="y">-</b><span>P(Yes | day)</span></div><div><b data-m="n">-</b><span>P(No | day)</span></div></div>
          <p class="c4d-msg c4d-nbm" data-m="msg"></p>
        </div>
      </div>`;
    const cv = el.querySelector('canvas'), $ = s => el.querySelector(s), chk = $('input[type=checkbox]');
    const fmt = v => v === 0 ? '0' : v < 0.001 ? v.toExponential(1) : v.toFixed(4);
    function rr(ctx, x, y, w, h, r) { ctx.beginPath(); ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r); ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath(); }
    function draw() {
      el.querySelectorAll('[data-w]').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.w === wq)));
      el.querySelectorAll('[data-d]').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.d === dq)));
      const R = nbTen(wq, dq, lap);
      $('[data-m=s]').textContent = `${st + 1} / ${NS}`;
      $('[data-m=y]').textContent = st >= 5 ? R.Yes.post.toFixed(3) : '-';
      $('[data-m=n]').textContent = st >= 5 ? R.No.post.toFixed(3) : '-';
      const zero = R.Yes.s === 0 ? 'Yes' : R.No.s === 0 ? 'No' : '';
      const MSG = [`Ten days of weather, wind and whether tennis was played. The new day: ${wq}, ${dq} wind. Play or not?`,
        `Priors: ${R.Yes.n} of the 10 days were Yes and ${R.No.n} were No, so P(Yes) = ${R.Yes.pr.toFixed(1)} and P(No) = ${R.No.pr.toFixed(1)}.`,
        `Weather: ${R.Yes.kw} of the ${R.Yes.n} Yes days and ${R.No.kw} of the ${R.No.n} No days were ${wq}.` + (lap ? ' Smoothing adds 1 to each count and 3 (the number of weather values) to each class size.' : (R.Yes.kw === 0 || R.No.kw === 0 ? ` A count of 0: that class's score will be 0, whatever else the day shows.` : '')),
        `Wind: ${R.Yes.kd} of the ${R.Yes.n} Yes days and ${R.No.kd} of the ${R.No.n} No days had ${dq} wind.` + (lap ? ' Smoothing adds 1 to each count and 2 to each class size.' : (R.Yes.kd === 0 || R.No.kd === 0 ? ' A count of 0 again.' : '')),
        `Multiply: score = prior × weather share × wind share. Yes: ${fmt(R.Yes.s)}, No: ${fmt(R.No.s)}.` + (zero && !lap ? ` The ${zero} score is 0: tick Laplace smoothing.` : ''),
        `Normalize: divide each score by their sum. P(${R.Yes.post >= R.No.post ? 'Yes' : 'No'} | day) = ${Math.max(R.Yes.post, R.No.post).toFixed(3)}, so predict ${R.Yes.post >= R.No.post ? 'Yes' : 'No'}.`];
      $('[data-m=msg]').textContent = MSG[st];
      if (!cv.offsetParent) return;
      const narrow = cv.parentElement.clientWidth < 520, g = G(), { ctx, w, h } = g.fit(cv, narrow ? 0.92 : 1.75), font = tok('--ui') || 'sans-serif', ink = tok('--ink'), ink2 = tok('--ink-2'), line = tok('--line');
      const CY = { Yes: [tok('--p-blue'), tok('--p-blue-soft')], No: [tok('--p-rose'), tok('--p-rose-soft')] }, GO = tok('--p-gold'), GOs = tok('--p-gold-soft');
      ctx.clearRect(0, 0, w, h);
      // the table
      const TW = narrow ? w : w * 0.47, rh = narrow ? h * 0.56 / 11.6 : h / 11.6, fs = Math.max(10, Math.min(16, rh * (narrow ? 0.6 : 0.56))), cw = [0.12, 0.36, 0.28, 0.24].map(v => v * TW);
      const cx = [0]; for (let k = 0; k < 3; k++) cx.push(cx[k] + cw[k]);
      ctx.textBaseline = 'middle'; ctx.textAlign = 'center';
      ['#', 'Weather', 'Wind', 'Play?'].forEach((t, k) => { ctx.fillStyle = tok('--sunk'); ctx.fillRect(cx[k], 0, cw[k], rh); ctx.strokeStyle = line; ctx.lineWidth = 1; ctx.strokeRect(cx[k] + .5, .5, cw[k], rh); ctx.fillStyle = ink; ctx.font = `700 ${fs}px ${font}`; ctx.fillText(t, cx[k] + cw[k] / 2, rh / 2); });
      TEN.forEach((t, i) => {
        const y = (i + 1) * rh, c = t[2], vals = [String(i + 1), t[0], t[1], t[2]];
        for (let k = 0; k < 4; k++) {
          ctx.fillStyle = st >= 1 && k === 3 ? CY[c][1] : tok('--surface'); ctx.fillRect(cx[k], y, cw[k], rh);
          ctx.strokeStyle = line; ctx.lineWidth = 1; ctx.strokeRect(cx[k] + .5, y + .5, cw[k], rh);
          ctx.fillStyle = st >= 1 && k === 3 ? CY[c][0] : ink; ctx.font = `${k === 3 && st >= 1 ? 700 : 400} ${fs}px ${font}`; ctx.fillText(vals[k], cx[k] + cw[k] / 2, y + rh / 2);
          const hi = (k === 1 && st >= 2 && t[0] === wq) || (k === 2 && st >= 3 && t[1] === dq);
          if (hi) { rr(ctx, cx[k] + 2.5, y + 2.5, cw[k] - 4, rh - 4, 3); ctx.strokeStyle = GO; ctx.lineWidth = 2.6; ctx.stroke(); }
        }
      });
      ctx.textAlign = 'left'; ctx.fillStyle = ink; ctx.font = `700 ${fs}px ${font}`;
      ctx.fillText(`new day: ${wq}, ${dq}`, 0, rh * 11.4);
      // the two class columns
      const X0 = narrow ? 0 : TW + w * 0.05, CWc = (w - X0) / 2, top = narrow ? h * 0.61 : 0, rs = narrow ? (h - top) / 9.7 : rh, lab = ['prior', 'weather', 'wind', 'score', 'posterior'], yL = k => top + rs * (1.6 + k * 1.75);
      ctx.font = `${fs * 0.92}px ${font}`; ctx.fillStyle = ink2;
      ['Yes', 'No'].forEach((c, j) => {
        const r = R[c], x = X0 + j * CWc + CWc * 0.06, ww = CWc * 0.86;
        ctx.textAlign = 'left'; ctx.fillStyle = CY[c][0]; ctx.font = `700 ${fs * 1.05}px ${font}`; ctx.fillText(`Play = ${c}`, x, top + rs * 0.5);
        const rowsTxt = [[`${r.n}/10`, r.pr], [r.fw, r.pw], [r.fd, r.pd], [fmt(r.s), null], [r.post.toFixed(3), r.post]];
        for (let k = 0; k < 5; k++) {
          if (st < k + 1) continue;
          const y = yL(k);
          ctx.fillStyle = ink2; ctx.font = `${fs * 0.86}px ${font}`; ctx.textAlign = 'left'; ctx.fillText(lab[k], x, y);
          ctx.fillStyle = k === 4 ? CY[c][0] : ink; ctx.font = `700 ${fs}px ${font}`; ctx.textAlign = 'right';
          const val = rowsTxt[k][1];
          ctx.fillText(k === 3 ? rowsTxt[k][0] : `${rowsTxt[k][0]}${k > 0 && k < 3 ? ' = ' + val.toFixed(2) : ''}`, x + ww, y);
          // bar under the line
          const bv = k === 3 ? r.s / Math.max(R.Yes.s, R.No.s, 1e-12) : val;
          rr(ctx, x, y + fs * 0.75, ww, fs * 0.55, fs * 0.27); ctx.fillStyle = tok('--sunk'); ctx.fill();
          if (bv > 0) { rr(ctx, x, y + fs * 0.75, Math.max(fs * 0.55, ww * bv), fs * 0.55, fs * 0.27); ctx.fillStyle = k === 2 || k === 1 ? GO : CY[c][0]; ctx.fill(); }
          else { ctx.fillStyle = GO; ctx.font = `700 ${fs * 0.86}px ${font}`; ctx.textAlign = 'left'; ctx.fillText('0', x + 3, y + fs * 1.05); }
        }
      });
      if (st >= 4 && !narrow) { ctx.fillStyle = ink2; ctx.font = `${fs * 0.86}px ${font}`; ctx.textAlign = 'center'; ctx.fillText('score = prior × weather × wind', X0 + CWc, h - rh * 0.3); }
    }
    function stop() { clearTimeout(timer); timer = 0; }
    function play() {
      stop(); if (reduced()) { st = NS - 1; draw(); return; }
      st = 0; draw();
      const tick = () => { if (!cv.offsetParent || st >= NS - 1) { stop(); return; } st++; draw(); timer = setTimeout(tick, 2300); };
      timer = setTimeout(tick, 1600);
    }
    $('[data-a=play]').onclick = play;
    $('[data-a=prev]').onclick = () => { stop(); st = Math.max(0, st - 1); draw(); };
    $('[data-a=next]').onclick = () => { stop(); st = Math.min(NS - 1, st + 1); draw(); };
    el.querySelectorAll('[data-w]').forEach(b => { b.onclick = () => { wq = b.dataset.w; draw(); }; });
    el.querySelectorAll('[data-d]').forEach(b => { b.onclick = () => { dq = b.dataset.d; draw(); }; });
    chk.onchange = () => { lap = chk.checked; draw(); };
    draw();
    const offTheme = G().onTheme ? G().onTheme(draw) : null;
    seen = whenSeen(el, play);
    return { redraw: draw, onSlide: play, destroy() { offTheme && offTheme(); stop(); seen && seen.disconnect(); } };
  };
})();
