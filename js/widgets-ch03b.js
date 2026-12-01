/* Chapter 3 animations (second file).
     Widgets.c3sweep   training as a search: a threshold sweeps across 200 labeled messages while the loss curve is drawn
   Contract: Widgets.NAME(el, ctx) -> { redraw(), onSlide?(), destroy?() }
   Animations play once when they first scroll into view (or when their slide opens), have a Replay
   button, and jump straight to the end state when the reader prefers reduced motion.
   Pure logic lives in W.c3blib so it can be tested with node:  require('./widgets-ch03b.js') */
(function () {
  'use strict';
  const root = typeof window !== 'undefined' ? window : globalThis;
  const W = (root.Widgets = root.Widgets || {});
  const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  /* ---------------- pure logic ---------------- */
  // The 200 labeled messages of Section 3.1 (links per 100 words), from the section's Python cell
  // (numpy default_rng(0), rounded to 2 decimals). Message i is spam when i is odd.
  const SPAM_X = [1.14, 4.79, 0.09, 5.17, 3.05, 5.58, 2.21, 6.52, 1.39, 2.98, 2.18, 5.07, 0.98, 4.65, 1.75, 3.83, 1.99, 4.49, 0.87, 6.67, 1.9, 7.19, 1.16, 5.56, 1.35, 5.15, 3.3, 3.53, 1.39, 5.35, 1.09, 4.67, 3.57, 5.87, 0.37, 5.57, 0.3, 4.79, 2.04, 7.39, 3.69, 7.42, 3.11, 6.25, 4.29, 4.5, 1.5, 8.14, 1.58, 7.1, 2.26, 3.07, 3.39, 6.05, 3.05, 5.63, 1.13, 6.11, 0.92, 3.94, 1.08, 3.13, 0.61, 4.21, 1.99, 4.59, 1.21, 7.11, 0.16, 1.47, 5.58, 6.09, 0.98, 4.01, 0.73, 2.89, 2.05, 6.5, 0.33, 8.2, 2.59, 3.99, 1.71, 3.25, 1.82, 6.01, 0.61, 7.07, 1.17, 7.7, 0.48, 7.52, 2.83, 3.82, 0.75, 6.65, 1.62, 4.06, 0.36, 2.76, 3.56, 6.58, 2.73, 3.28, 2.34, 2.95, 1.81, 5.99, 2.07, 5.62, 1.66, 5.17, 3.6, 5.32, 3.34, 3.79, 0.95, 6.16, 0.8, 6.86, 2.45, 6.35, 0.57, 2.72, 3.24, 3.77, 2.54, 5.41, 2.09, 3.35, 2.38, 5.43, 2.84, 7.12, 2.47, 6.67, 2.42, 6.84, 3.55, 6.97, 0.65, 5.68, 3.9, 5.61, 1.68, 4.43, 1.75, 4.83, 4.2, 6.73, 0.01, 5.13, 1.49, 4.18, 3.92, 2.62, 1.52, 4.83, 3.1, 1.16, 0.21, 4.52, 3.23, 4.62, 0.94, 4.92, 2.16, 2.62, 1.01, 6.47, 2.47, 5.08, 2.95, 5.59, 0.58, 4.76, 3.23, 6.65, 2.29, 4.62, 0.59, 3.33, 0.87, 4.68, 0.97, 5.83, 0.73, 7.22, 0.69, 4.24, 3.03, 2.91, 1.73, 4.92, 2.69, 7.63, 4.07, 4.06, 2.47, 5.94];
  const SPAM_Y = SPAM_X.map((_, i) => i % 2);
  // fraction of mistakes of the rule "spam if x > t"
  function errRate(xs, ys, t) { let m = 0; for (let i = 0; i < xs.length; i++) if ((xs[i] > t ? 1 : 0) !== ys[i]) m++; return m / xs.length; }
  // the learner of Section 3.1: try every midpoint between neighboring values, keep the first one with the fewest mistakes
  function bestThreshold(xs, ys) {
    const s = xs.slice().sort((a, b) => a - b); let bt = s[0], be = Infinity;
    for (let i = 0; i + 1 < s.length; i++) { if (s[i + 1] === s[i]) continue; const t = (s[i] + s[i + 1]) / 2, e = errRate(xs, ys, t); if (e < be - 1e-12) { be = e; bt = t; } }
    return { t: bt, err: be };
  }
  W.c3blib = { SPAM_X, SPAM_Y, errRate, bestThreshold };
  if (typeof document === 'undefined') { if (typeof module !== 'undefined') module.exports = W.c3blib; return; }

  const G = () => root.GD;
  function whenSeen(el, cb) {
    if (!('IntersectionObserver' in root)) { cb(); return { disconnect() {} }; }
    const io = new IntersectionObserver(es => { if (es.some(e => e.isIntersecting)) { io.disconnect(); cb(); } }, { threshold: 0.35 });
    io.observe(el); return io;
  }
  if (!document.getElementById('c3b-style')) {
    const st = document.createElement('style'); st.id = 'c3b-style';
    st.textContent = `
.c3b-wrap canvas { width: 100%; display: block; }
.c3b-note { font: 400 .84em/1.45 var(--ui); color: var(--ink-2); margin: .5em 0; }
.c3b-note b { color: var(--ink); }`;
    document.head.appendChild(st);
  }

  /* ====================================================================
     c3sweep: training = searching for the parameter with the smallest loss
     ==================================================================== */
  W.c3sweep = function (el) {
    const X = SPAM_X, Y = SPAM_Y, T0 = 0, T1 = 9, best = bestThreshold(X, Y);
    // jitter for the dot strips (fixed, so every frame is the same picture)
    const jit = X.map((_, i) => ((i * 7919) % 97) / 97 - 0.5);
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Training as a search')}</b></div>
      <div class="bench-b c3b-wrap">
        <div><canvas class="c3b-sweep" role="img" aria-label="Top: 200 labeled messages placed by links per 100 words, not spam on the upper strip and spam on the lower strip, with a vertical threshold line that sweeps from 0 to 9. Bottom: the fraction of mistakes of the rule spam if links exceed the threshold, drawn as the threshold moves. The curve falls from 0.5 to its lowest value, ${(best.err * 100).toFixed(1)} percent at ${best.t.toFixed(2)} links, and rises again."></canvas></div>
        <div class="panel">
          <div class="metrics"><div><span>Threshold t</span><b class="m0">–</b></div><div><span>Mistakes L(t)</span><b class="m1">–</b></div><div><span>Best so far</span><b class="m2">–</b></div></div>
          <p class="c3b-note">The model is the rule <b>"spam if links &gt; t"</b>. Training tries every threshold and scores each one by its fraction of mistakes on the 200 labeled messages. The lowest point of the curve is the learned rule.</p>
          <div class="btns"><button class="btn primary" data-a="play">Replay</button><button class="btn" data-a="end">Show the end</button></div>
        </div>
      </div>`;
    const $ = q => el.querySelector(q), cv = $('.c3b-sweep');
    // the loss curve on a fine grid
    const grid = []; for (let k = 0; k <= 450; k++) { const t = T0 + (T1 - T0) * k / 450; grid.push([t, errRate(X, Y, t)]); }
    let t = T1, raf = 0, last = 0, seen = null;
    function draw() {
      const L = errRate(X, Y, t);
      let bt = T0, be = Infinity; for (const [g, e] of grid) { if (g > t) break; if (e < be - 1e-12) { be = e; bt = g; } }
      const done = t >= T1 - 1e-9;
      if (done) { bt = best.t; be = best.err; }
      $('.m0').textContent = (done ? best.t : t).toFixed(2);
      $('.m1').textContent = ((done ? best.err : L) * 100).toFixed(1) + '%';
      $('.m2').textContent = (be * 100).toFixed(1) + '% at ' + bt.toFixed(2);
      if (!cv.offsetParent) return;
      const F = G().fit(cv, 1.55), ctx = F.ctx, w = F.w, h = F.h, fs = Math.max(10, Math.min(13, w / 40));
      const css = n => G().css(n), x0 = fs * 5, x1 = w - 10, XS = v => x0 + (v - T0) / (T1 - T0) * (x1 - x0);
      ctx.clearRect(0, 0, w, h);
      ctx.font = `600 ${fs}px ${css('--ui') || 'sans-serif'}`;
      // strips of dots
      const sTop = 8, sH = h * 0.17, gap = 6;
      [[0, '--p-teal', 'not spam'], [1, '--p-orange', 'spam']].forEach(([c, col, lab], r) => {
        const yc = sTop + r * (sH + gap) + sH / 2;
        ctx.fillStyle = css('--sunk'); ctx.fillRect(x0, yc - sH / 2, x1 - x0, sH);
        ctx.fillStyle = css(col); ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
        ctx.fillText(lab, x0 - 6, yc);
        for (let i = 0; i < X.length; i++) if (Y[i] === c) {
          const wrong = (X[i] > t ? 1 : 0) !== c;
          ctx.globalAlpha = wrong ? 1 : 0.55;
          ctx.beginPath(); ctx.arc(XS(X[i]), yc + jit[i] * sH * 0.75, wrong ? 3.6 : 2.8, 0, 7);
          if (wrong) { ctx.strokeStyle = css('--warn'); ctx.lineWidth = 1.6; ctx.stroke(); }
          ctx.fillStyle = css(col); ctx.fill();
        }
        ctx.globalAlpha = 1;
      });
      // the loss curve
      const pTop = sTop + 2 * sH + gap + fs * 2.2, pBot = h - fs * 2.4, YS = v => pBot - v / 0.55 * (pBot - pTop);
      ctx.strokeStyle = css('--gray'); ctx.lineWidth = 1.2; ctx.beginPath(); ctx.moveTo(x0, pTop - 4); ctx.lineTo(x0, pBot); ctx.lineTo(x1, pBot); ctx.stroke();
      ctx.fillStyle = css('--ink-2'); ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
      [0, 0.25, 0.5].forEach(v => ctx.fillText((v * 100) + '%', x0 - 5, YS(v)));
      ctx.textAlign = 'center'; ctx.textBaseline = 'top';
      for (let v = 0; v <= 9; v += 1) ctx.fillText(String(v), XS(v), pBot + 4);
      ctx.fillText('threshold t (links per 100 words)', (x0 + x1) / 2, pBot + fs * 1.3);
      ctx.save(); ctx.translate(fs * 1.2, (pTop + pBot) / 2); ctx.rotate(-Math.PI / 2); ctx.fillText('mistakes L(t)', 0, 0); ctx.restore();
      ctx.strokeStyle = css('--p-blue'); ctx.lineWidth = 2.6; ctx.beginPath();
      let first = true; for (const [g, e] of grid) { if (g > t) break; first ? ctx.moveTo(XS(g), YS(e)) : ctx.lineTo(XS(g), YS(e)); first = false; } ctx.stroke();
      // best so far
      ctx.fillStyle = css(done ? '--maroon-ink' : '--p-blue'); ctx.beginPath(); ctx.arc(XS(bt), YS(be), done ? 6 : 4.5, 0, 7); ctx.fill();
      if (done) {
        ctx.textAlign = 'left'; ctx.textBaseline = 'bottom'; ctx.fillStyle = css('--maroon-ink'); ctx.font = `700 ${fs}px ${css('--ui') || 'sans-serif'}`;
        const lab = `learned: t = ${best.t.toFixed(2)}, ${(best.err * 100).toFixed(1)}% mistakes`, tw = ctx.measureText(lab).width;
        if (XS(bt) + 10 + tw <= x1) ctx.fillText(lab, XS(bt) + 10, YS(be) - 6);
        else { ctx.textAlign = 'right'; ctx.fillText(lab, x1, YS(be) - fs * 1.6); }
      }
      // the moving threshold line through both panels
      ctx.strokeStyle = css('--p-slate'); ctx.lineWidth = 2; ctx.setLineDash([6, 4]);
      ctx.beginPath(); ctx.moveTo(XS(done ? best.t : t), sTop - 2); ctx.lineTo(XS(done ? best.t : t), pBot); ctx.stroke(); ctx.setLineDash([]);
    }
    const stop = () => { if (raf) cancelAnimationFrame(raf); raf = 0; };
    function play() {
      stop();
      if (G().reducedMotion()) { t = T1; draw(); return; }
      t = T0; last = 0;
      const secs = 7, step = ts => {
        if (!cv.offsetParent) { stop(); t = T1; return; }
        if (!last) last = ts;
        t = Math.min(T1, t + (ts - last) / 1000 * (T1 - T0) / secs); last = ts;
        draw();
        raf = t < T1 ? requestAnimationFrame(step) : 0;
      };
      raf = requestAnimationFrame(step);
    }
    $('[data-a=play]').onclick = play;
    $('[data-a=end]').onclick = () => { stop(); t = T1; draw(); };
    draw();
    seen = whenSeen(el, () => { if (!G().reducedMotion()) play(); });
    return { redraw: draw, onSlide: draw, destroy() { stop(); seen && seen.disconnect(); } };
  };
})();
