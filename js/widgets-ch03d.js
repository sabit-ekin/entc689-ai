/* Chapter 3 animations (Section 3.3, the machine learning pipeline).
     Widgets.c3drift   a deployed model ages: month by month the live sensor readings drift away from the
                       training data, the accuracy of the fixed model falls, and monitoring triggers a retrain
   Contract: Widgets.NAME(el, ctx) -> { redraw(), onSlide?(), destroy?() }
   The animation plays once when it first scrolls into view (or when its slide opens), has a Replay
   button, and jumps straight to the end state when the reader prefers reduced motion.
   Pure logic lives in W.c3dlib so it can be tested with node:  require('./widgets-ch03d.js') */
(function () {
  'use strict';
  const root = typeof window !== 'undefined' ? window : globalThis;
  const W = (root.Widgets = root.Widgets || {});
  const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  /* ---------------- pure logic ---------------- */
  // Pumps: one sensor reading (bearing temperature, deg C). Healthy pumps read N(68, 4), pumps that fail
  // within 30 days read N(78, 4); 30% fail. The model is the rule "fail if reading > t", with t learned
  // from 1,000 labeled pumps. After deployment the sensor drifts: it reads 0.75 deg C higher every month.
  // Accuracy is measured each month on the same 2,000 live pumps; when it falls below the alert level the
  // model is retrained on 1,000 freshly labeled pumps from that month.
  const P = { mu0: 68, mu1: 78, sd: 4, pFail: 0.3, drift: 0.75, months: 12, alert: 0.80, nTrain: 1000, nLive: 2000, seedTrain: 1, seedLive: 101 };
  function mulberry32(a) { return function () { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
  function pumps(n, seed) {
    const r = mulberry32(seed), xs = [], ys = [];
    for (let i = 0; i < n; i++) {
      const y = r() < P.pFail ? 1 : 0, u1 = r() || 1e-12, u2 = r();
      xs.push((y ? P.mu1 : P.mu0) + P.sd * Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2)); ys.push(y);
    }
    return { xs, ys };
  }
  // fraction of pumps classified correctly by "fail if reading + off > t"
  function accuracy(xs, ys, t, off) { let c = 0; for (let i = 0; i < xs.length; i++) if ((xs[i] + off > t ? 1 : 0) === ys[i]) c++; return c / xs.length; }
  // try every midpoint between neighboring readings, keep the first with the highest accuracy
  function bestThreshold(xs, ys) {
    const s = xs.slice().sort((a, b) => a - b); let bt = s[0], ba = -1;
    for (let i = 0; i + 1 < s.length; i++) { if (s[i + 1] === s[i]) continue; const t = (s[i] + s[i + 1]) / 2, a = accuracy(xs, ys, t, 0); if (a > ba + 1e-12) { ba = a; bt = t; } }
    return bt;
  }
  function simulate() {
    const tr = pumps(P.nTrain, P.seedTrain), live = pumps(P.nLive, P.seedLive), t0 = bestThreshold(tr.xs, tr.ys);
    let t = t0; const rows = [];
    for (let m = 0; m <= P.months; m++) {
      const off = P.drift * m, row = { m, off, t, acc: accuracy(live.xs, live.ys, t, off), never: accuracy(live.xs, live.ys, t0, off) };
      if (m > 0 && row.acc < P.alert) {
        const fresh = pumps(P.nTrain, 100 + m);
        row.tNew = bestThreshold(fresh.xs.map(x => x + off), fresh.ys);
        row.after = accuracy(live.xs, live.ys, row.tNew, off); t = row.tNew;
      }
      rows.push(row);
    }
    const base = 1 - live.ys.reduce((a, b) => a + b, 0) / live.ys.length;   // "no pump ever fails"
    return { t0, rows, live, base };
  }
  // animation timeline (seconds): move one month, and at a retrain month hold on the alarm, then on the new model
  const SEG = 0.75, HOLD1 = 0.7, HOLD2 = 1.0;
  function timeline(rows) {
    const ev = []; let T = 0;
    for (let m = 1; m < rows.length; m++) {
      ev.push({ a: T, b: T + SEG, kind: 'move', m }); T += SEG;
      if (rows[m].after !== undefined) { ev.push({ a: T, b: T + HOLD1, kind: 'alarm', m }); T += HOLD1; ev.push({ a: T, b: T + HOLD2, kind: 'retrain', m }); T += HOLD2; }
    }
    return { ev, T };
  }
  // state at time s: month position mm (float), the last month whose retrain is applied (-1: none), alarm flag
  function stateAt(rows, tl, s) {
    let mm = 0, applied = -1, alarm = false;
    for (const e of tl.ev) {
      if (s < e.a) break;
      const u = Math.min(1, (s - e.a) / (e.b - e.a));
      if (e.kind === 'move') mm = e.m - 1 + u;
      else if (e.kind === 'alarm') { mm = e.m; alarm = s < e.b; }
      else { mm = e.m; applied = e.m; }
    }
    return { mm, applied, alarm };
  }
  function thresholdAt(R, applied) { return applied < 0 ? R.t0 : R.rows[applied].tNew; }
  const npdf = (x, m, s) => Math.exp(-0.5 * ((x - m) / s) ** 2) / (s * Math.sqrt(2 * Math.PI));
  const mixPdf = (x, off) => (1 - P.pFail) * npdf(x - off, P.mu0, P.sd) + P.pFail * npdf(x - off, P.mu1, P.sd);
  W.c3dlib = { P, mulberry32, pumps, accuracy, bestThreshold, simulate, timeline, stateAt, thresholdAt, mixPdf };
  if (typeof document === 'undefined') { if (typeof module !== 'undefined') module.exports = W.c3dlib; return; }

  const G = () => root.GD;
  function whenSeen(el, cb) {
    if (!('IntersectionObserver' in root)) { cb(); return { disconnect() {} }; }
    const io = new IntersectionObserver(es => { if (es.some(e => e.isIntersecting)) { io.disconnect(); cb(); } }, { threshold: 0.35 });
    io.observe(el); return io;
  }
  if (!document.getElementById('c3d-style')) {
    const st = document.createElement('style'); st.id = 'c3d-style';
    st.textContent = `
.c3d-wrap canvas { width: 100%; display: block; }
/* the widget never changes height between states: the canvas has a fixed aspect, the tiles never wrap */
.c3d-wrap .metrics b { white-space: nowrap; font-variant-numeric: tabular-nums; }
.c3d-note { font: 400 .84em/1.45 var(--ui); color: var(--ink-2); margin: .5em 0; }
.c3d-note b { color: var(--ink); }`;
    document.head.appendChild(st);
  }

  /* ====================================================================
     c3drift: a deployed model ages, monitoring catches it, retraining restores it
     ==================================================================== */
  W.c3drift = function (el) {
    const R = simulate(), rows = R.rows, tl = timeline(rows), M = P.months;
    const pct = v => (v * 100).toFixed(1) + '%';
    const firstRe = rows.find(r => r.after !== undefined);
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'A deployed model ages')}</b></div>
      <div class="bench-b c3d-wrap">
        <div><canvas class="c3d-cv" role="img" aria-label="Top: the distribution of a pump sensor reading in the training data and in the live data. Month by month the live distribution slides to the right, away from the training data, while the model's threshold stays fixed. Bottom: the model's accuracy per month on 2,000 live pumps. It starts at ${pct(rows[0].acc)}, falls below the 80 percent alert level in month ${firstRe.m} (${pct(firstRe.acc)}), and a retrain restores it to ${pct(firstRe.after)}. A model that is never retrained ends the year at ${pct(rows[M].never)}, below the ${pct(R.base)} of always predicting that no pump fails."></canvas></div>
        <div class="panel">
          <div class="metrics"><div><span>Month</span><b class="m0">–</b></div><div><span>Sensor drift</span><b class="m1">–</b></div><div><span>Accuracy</span><b class="m2">–</b></div></div>
          <p class="c3d-note">The model is the rule <b>"fail if reading &gt; t"</b>, learned before deployment. After that the sensor reads <b>${P.drift} °C</b> higher every month. Nothing in the model changes; its accuracy still falls. When monitoring sees it drop below <b>80%</b>, the model is retrained on fresh labeled data.</p>
          <div class="btns"><button class="btn primary" data-a="play">Replay</button><button class="btn" data-a="end">Show the end</button></div>
        </div>
      </div>`;
    const $ = q => el.querySelector(q), cv = $('.c3d-cv');
    let s = tl.T, raf = 0, last = 0, seen = null;
    function draw() {
      const st = stateAt(rows, tl, s), mm = st.mm, off = P.drift * mm, t = thresholdAt(R, st.applied);
      const accNow = accuracy(R.live.xs, R.live.ys, t, off);
      $('.m0').textContent = String(Math.floor(mm + 1e-9));
      $('.m1').textContent = '+' + off.toFixed(2) + ' °C';
      $('.m2').textContent = pct(accNow);
      if (!cv.offsetParent) return;
      const F = G().fit(cv, 1.5), ctx = F.ctx, w = F.w, h = F.h, fs = Math.max(10, Math.min(13, w / 38));
      const css = n => G().css(n), font = (wt, k) => `${wt} ${fs * (k || 1)}px ${css('--ui') || 'sans-serif'}`;
      ctx.clearRect(0, 0, w, h);
      const x0 = fs * 3.4, x1 = w - 8;
      // keep a label inside [x0, x1]
      const put = (txt, x, y, align) => {
        const tw = ctx.measureText(txt).width; let a = align || 'left';
        let xl = a === 'left' ? x : a === 'right' ? x - tw : x - tw / 2;
        xl = Math.max(x0 - fs * 3, Math.min(x1 - tw, xl)); ctx.textAlign = 'left'; ctx.fillText(txt, xl, y);
      };
      // ---- top: distributions ----
      const XMIN = 50, XMAX = 100, XS = v => x0 + (v - XMIN) / (XMAX - XMIN) * (x1 - x0);
      const dTop = fs * 2.6, dBot = h * 0.42, peak = mixPdf(P.mu0, 0) * 1.08, YD = v => dBot - v / peak * (dBot - dTop);
      const curve = o => { ctx.beginPath(); for (let k = 0; k <= 200; k++) { const v = XMIN + (XMAX - XMIN) * k / 200; k ? ctx.lineTo(XS(v), YD(mixPdf(v, o))) : ctx.moveTo(XS(v), YD(mixPdf(v, o))); } };
      curve(off); ctx.lineTo(XS(XMAX), dBot); ctx.lineTo(XS(XMIN), dBot); ctx.closePath();
      ctx.globalAlpha = 0.28; ctx.fillStyle = css('--p-orange'); ctx.fill(); ctx.globalAlpha = 1;
      ctx.strokeStyle = css('--p-orange'); ctx.lineWidth = 2; curve(off); ctx.stroke();
      ctx.strokeStyle = css('--p-blue'); ctx.lineWidth = 2.4; curve(0); ctx.stroke();
      ctx.strokeStyle = css('--gray'); ctx.lineWidth = 1.2; ctx.beginPath(); ctx.moveTo(x0, dBot); ctx.lineTo(x1, dBot); ctx.stroke();
      ctx.font = font(500, 0.9); ctx.fillStyle = css('--ink-2'); ctx.textBaseline = 'top';
      for (let v = 50; v <= 100; v += 10) { ctx.textAlign = v === 100 ? 'right' : 'center'; ctx.fillText(String(v), v === 100 ? x1 : XS(v), dBot + 3); }
      ctx.textAlign = 'right'; ctx.fillText('°C', x1, dBot + 3 + fs * 1.05);
      ctx.font = font(700); ctx.textBaseline = 'alphabetic';
      ctx.fillStyle = css('--p-blue'); put('training data', XS(P.mu0) - fs * 0.6, YD(mixPdf(P.mu0, 0)) - 6, 'right');
      ctx.fillStyle = css('--p-orange'); put('live, month ' + Math.floor(mm + 1e-9), x1, dTop + fs * 0.4, 'right');
      // the model's threshold
      const tc = st.alarm ? css('--warn') : css('--maroon-ink');
      ctx.strokeStyle = tc; ctx.lineWidth = 2.2; ctx.setLineDash([6, 4]);
      ctx.beginPath(); ctx.moveTo(XS(t), fs * 1.5); ctx.lineTo(XS(t), dBot); ctx.stroke(); ctx.setLineDash([]);
      ctx.fillStyle = tc; ctx.font = font(700, 0.95);
      put(`model: fail if reading > ${t.toFixed(1)}`, XS(t) + 6, fs * 1.2, 'left');
      // ---- bottom: accuracy per month ----
      const aTop = h * 0.42 + fs * 3.6, aBot = h - fs * 1.9, AMIN = 0.4, AMAX = 1, YA = v => aBot - (v - AMIN) / (AMAX - AMIN) * (aBot - aTop);
      const slot = (x1 - x0) / (M + 1), bw = slot * 0.62, BX = m => x0 + slot * (m + 0.5);
      ctx.strokeStyle = css('--gray'); ctx.lineWidth = 1.2; ctx.beginPath(); ctx.moveTo(x0, aTop - 4); ctx.lineTo(x0, aBot); ctx.lineTo(x1, aBot); ctx.stroke();
      ctx.font = font(500, 0.9); ctx.fillStyle = css('--ink-2'); ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
      [0.4, 0.6, 0.8, 1].forEach(v => ctx.fillText((v * 100) + '%', x0 - 4, YA(v)));
      ctx.textAlign = 'center'; ctx.textBaseline = 'top';
      for (let m = 0; m <= M; m += (w < 420 ? 2 : 1)) ctx.fillText(String(m), BX(m), aBot + 3);
      // legend line above the panel: never retrained, alert level, and the panel title when there is room
      const ly = aTop - fs * 1.6; ctx.font = font(600, 0.9); ctx.textBaseline = 'middle'; ctx.lineWidth = 1.8;
      let lx = x0;
      [['--gray', 'never retrained', [5, 4]], ['--warn', 'alert 80%', [4, 4]]].forEach(([c, lab, dash]) => {
        ctx.strokeStyle = css(c); ctx.setLineDash(dash); ctx.beginPath(); ctx.moveTo(lx, ly); ctx.lineTo(lx + fs * 1.8, ly); ctx.stroke(); ctx.setLineDash([]);
        ctx.fillStyle = css(c === '--gray' ? '--ink-2' : c); ctx.textAlign = 'left'; ctx.fillText(lab, lx + fs * 2.3, ly);
        lx += fs * 2.3 + ctx.measureText(lab).width + fs * 1.2;
      });
      ctx.fillStyle = css('--ink-2'); ctx.textAlign = 'right';
      if (x1 - lx > ctx.measureText('accuracy by month').width + 6) ctx.fillText('accuracy by month', x1, ly);
      // alert level
      ctx.strokeStyle = css('--warn'); ctx.lineWidth = 1.4; ctx.setLineDash([4, 4]);
      ctx.beginPath(); ctx.moveTo(x0, YA(P.alert)); ctx.lineTo(x1, YA(P.alert)); ctx.stroke(); ctx.setLineDash([]);
      // bars up to the current month
      const shown = Math.floor(mm + 1e-9);
      for (let m = 0; m <= shown; m++) {
        const r = rows[m], low = r.after !== undefined;
        ctx.fillStyle = css(low ? '--warn' : '--p-blue'); ctx.globalAlpha = low ? 0.9 : 0.8;
        ctx.fillRect(BX(m) - bw / 2, YA(r.acc), bw, aBot - YA(r.acc)); ctx.globalAlpha = 1;
        if (low && st.applied >= m) {   // the retrain restores the accuracy
          ctx.strokeStyle = css('--good'); ctx.lineWidth = 2.4;
          ctx.beginPath(); ctx.moveTo(BX(m), YA(r.acc) - 3); ctx.lineTo(BX(m), YA(r.after) + 4); ctx.stroke();
          ctx.fillStyle = css('--good'); ctx.beginPath(); ctx.moveTo(BX(m), YA(r.after) - 2); ctx.lineTo(BX(m) - 5, YA(r.after) + 6); ctx.lineTo(BX(m) + 5, YA(r.after) + 6); ctx.closePath(); ctx.fill();
          ctx.font = font(700, 0.9); ctx.textBaseline = 'bottom'; put('retrain', BX(m), YA(r.after) - 4, 'center');
        }
      }
      // the same model, never retrained
      ctx.strokeStyle = css('--gray'); ctx.lineWidth = 1.8; ctx.setLineDash([5, 4]); ctx.beginPath();
      for (let m = 0; m <= shown; m++) m ? ctx.lineTo(BX(m), YA(rows[m].never)) : ctx.moveTo(BX(m), YA(rows[m].never));
      ctx.stroke(); ctx.setLineDash([]);
      if (st.alarm) { ctx.fillStyle = css('--warn'); ctx.font = font(700, 0.95); ctx.textBaseline = 'middle'; put('alert', BX(shown) + bw / 2 + 5, YA(rows[shown].acc), 'left'); }
    }
    const stop = () => { if (raf) cancelAnimationFrame(raf); raf = 0; };
    function play() {
      stop();
      if (G().reducedMotion()) { s = tl.T; draw(); return; }
      s = 0; last = 0;
      const step = ts => {
        if (!cv.offsetParent) { stop(); s = tl.T; return; }
        if (!last) last = ts;
        s = Math.min(tl.T, s + (ts - last) / 1000); last = ts;
        draw();
        raf = s < tl.T ? requestAnimationFrame(step) : 0;
      };
      raf = requestAnimationFrame(step);
    }
    $('[data-a=play]').onclick = play;
    $('[data-a=end]').onclick = () => { stop(); s = tl.T; draw(); };
    draw();
    seen = whenSeen(el, () => { if (!G().reducedMotion()) play(); });
    return { redraw: draw, onSlide: draw, destroy() { stop(); seen && seen.disconnect(); } };
  };
})();
