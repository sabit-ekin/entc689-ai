/* Chapter 11 (Transformers and large language models), fourth widget file: Section 11.4 (positional encoding).
   c11pe     the sinusoidal encodings of positions 0-49 with d = 32 as a heat map, next to a 6-bit binary
             counter and to the matrix of dot products p_s . p_t. Pick a position: its length and its distance
             to the next position and to the position ten further on. For the sinusoids these never change.
   c11clock  four (sin, cos) pairs of d = 32 as clock hands turning at their own speed omega_i (pairs 0, 2, 4, 6).
             A shift by k turns every hand by k omega_i, whatever the position: a rotation.
   c11rope   rotary position embedding in two dimensions: q is turned by m theta, k by n theta (theta = 0.5).
             The score q.k depends only on m - n; "Shift both" moves both positions and keeps the score.
   The numbers match tools/figures/fig114.py (same formulas: base 10000, sin in even and cos in odd columns).
   Needs widgets-ch11a.js (styles) and widgets-ch11b.js (.c11-seg) first.
   Contract: Widgets.NAME(el, ctx) -> { redraw(), onSlide?(), destroy?() }. Fixed height in every state. */
(function () {
  'use strict';
  const root = typeof window !== 'undefined' ? window : globalThis;
  const W = (root.Widgets = root.Widgets || {});
  let uid = 0;
  const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  /* ---------------- the encodings (same as fig114.py) ---------------- */
  const D = 32, T = 50, BITS = 6;
  const omega = (i, d) => Math.pow(10000, -2 * i / (d || D));
  function pe(t, d) {
    d = d || D;
    const v = new Array(d);
    for (let i = 0; i < d / 2; i++) { v[2 * i] = Math.sin(t * omega(i, d)); v[2 * i + 1] = Math.cos(t * omega(i, d)); }
    return v;
  }
  const bits = t => Array.from({ length: BITS }, (_, b) => (t >> b) & 1);
  const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);
  const dist = (a, b) => Math.sqrt(a.reduce((s, v, i) => s + (v - b[i]) * (v - b[i]), 0));
  const rot = (v, a) => [Math.cos(a) * v[0] - Math.sin(a) * v[1], Math.sin(a) * v[0] + Math.cos(a) * v[1]];
  W.c11lib4 = { pe, omega, bits, dot, dist, rot };
  if (typeof document === 'undefined') return;

  const G = () => root.GD;
  const reduced = () => (G() && G().reducedMotion) ? G().reducedMotion() : false;
  function whenSeen(el, cb) {
    if (!('IntersectionObserver' in root)) { cb(); return { disconnect() {} }; }
    const io = new IntersectionObserver(es => { if (es.some(e => e.isIntersecting)) { io.disconnect(); cb(); } }, { threshold: 0.35 });
    io.observe(el);
    return io;
  }
  const f3 = v => (Math.abs(v) < 5e-4 ? 0 : v).toFixed(3).replace('-', '−');
  const f2 = v => (Math.abs(v) < 5e-3 ? 0 : v).toFixed(2).replace('-', '−');

  if (!document.getElementById('c11d-style')) {
    const st = document.createElement('style'); st.id = 'c11d-style';
    st.textContent = `
.c11-pe canvas { width: 100%; display: block; cursor: pointer; }
.c11-pe .key { display: flex; flex-wrap: wrap; gap: .1em .5em; align-items: center; align-content: flex-start; height: 2.9em; margin-top: .3em; font: 500 .74em var(--ui); color: var(--ink-2); }
.c11-pe .key i { display: inline-block; width: 6em; height: .7em; border-radius: 3px; }
.c11-pe .say, .c11-ck .say, .c11-rp .say { font: 400 .82em/1.45 var(--ui); background: var(--sunk); border-radius: 8px; padding: .45em .7em; height: 7.4em; overflow: hidden; }
.c11-pe .say b, .c11-ck .say b, .c11-rp .say b { color: var(--ink); }
.c11-ck svg, .c11-rp svg { width: 100%; height: auto; display: block; }
.c11-ck svg { max-height: 15em; }
.c11-rp svg { max-height: 17.5em; }
.c11-ck .say { height: 4.6em; }
.c11-ck .pf, .c11-rp .pf { fill: var(--ps); stroke: var(--pc); stroke-width: 1.4; }
.c11-ck .ps, .c11-rp .ps { stroke: var(--pc); fill: none; }
.c11-ck .pd, .c11-rp .pd { fill: var(--pc); }
.c11-ck .pt, .c11-rp .pt { fill: var(--pc); }
.c11-ck .ax, .c11-rp .ax { stroke: var(--line); stroke-width: 1; fill: none; }
.c11-ck .ctls { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr) auto; gap: .5em 1em; align-items: end; }
@media (max-width: 640px) { .c11-ck .ctls { grid-template-columns: minmax(0, 1fr); } .c11-ck .say { height: 10.2em; } .c11-pe .say, .c11-rp .say { height: 9.6em; } }
`;
    document.head.appendChild(st);
  }

  /* ====================================================================
     c11pe: positions as a heat map; sinusoids vs binary vs dot products
     ==================================================================== */
  W.c11pe = function (el) {
    const id = 'c11p-' + (++uid);
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Positions as patterns')}</b><span class="mini">d = 32, positions 0–49</span></div>
      <div class="bench-b c11-pe">
        <div><canvas aria-label="Heat map: one column per position, one row per dimension; click a column to choose a position."></canvas>
          <div class="key"><span class="lo">−1</span><i></i><span class="hi">+1</span><span class="cap" style="margin-left:auto"></span></div></div>
        <div class="panel">
          <div class="c11-seg" role="group" aria-label="What to show"><button class="btn" type="button" data-m="sin" aria-pressed="true">Sinusoids</button><button class="btn" type="button" data-m="bin" aria-pressed="false">Binary</button><button class="btn" type="button" data-m="dot" aria-pressed="false">Dot products</button></div>
          <div class="ctl"><div class="r"><label for="${id}-t">Position t</label><output for="${id}-t"></output></div><input type="range" id="${id}-t" min="0" max="49" step="1" value="7"></div>
          <div class="metrics"><div><span class="m1">Length</span><b class="v1">–</b></div><div><span>Distance to t+1</span><b class="v2">–</b></div><div><span>Distance to t+10</span><b class="v3">–</b></div></div>
          <div class="say" aria-live="polite"></div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s), cv = $('canvas'), tIn = $(`#${id}-t`), say = $('.say');
    let mode = 'sin';
    const vec = t => (mode === 'bin' ? bits(t) : pe(t));
    function color(v, lo, mid, hi) {        // v in [-1, 1]
      const a = Math.min(1, Math.abs(v)), c = v < 0 ? lo : hi;
      return `rgb(${mid.map((m, k) => Math.round(m + (c[k] - m) * a)).join(',')})`;
    }
    function draw() {
      if (!cv.offsetParent) return;
      const g = G(), t = +tIn.value;
      const slides = document.documentElement.classList.contains('slides');
      const { ctx, w, h } = g.fit(cv, slides ? 2.0 : 1.7);
      const lo = g.rgb(g.css('--p-blue')), hi = g.rgb(g.css('--p-orange')), mid = g.rgb(g.css('--surface'));
      const ink = g.css('--ink'), ink2 = g.css('--ink-2');
      ctx.clearRect(0, 0, w, h);
      const L = 40, B = 20, Tp = 4, R = 4, gw = w - L - R, gh = h - B - Tp;
      ctx.font = '500 10.5px ' + (g.css('--ui') || 'sans-serif');
      ctx.fillStyle = ink2;
      if (mode === 'dot') {
        const cs = Math.min(gw / T, gh / T), x0 = L + (gw - cs * T) / 2, y0 = Tp;
        const P = Array.from({ length: T }, (_, s) => pe(s));
        for (let s = 0; s < T; s++) for (let u = 0; u < T; u++) {
          ctx.fillStyle = color(dot(P[s], P[u]) / (D / 2), lo, mid, hi);
          ctx.fillRect(x0 + u * cs, y0 + s * cs, Math.ceil(cs), Math.ceil(cs));
        }
        ctx.strokeStyle = ink; ctx.lineWidth = 1.6;
        ctx.strokeRect(x0, y0 + t * cs, cs * T, cs);
        ctx.fillStyle = ink2; ctx.textAlign = 'right';
        [0, 10, 20, 30, 40, 49].forEach(s => ctx.fillText(String(s), x0 - 4, y0 + s * cs + cs / 2 + 3.5));
        ctx.textAlign = 'center';
        [0, 10, 20, 30, 40, 49].forEach(s => ctx.fillText(String(s), x0 + s * cs + cs / 2, y0 + T * cs + 13));
        $('.cap').textContent = 'row s, column u: pₛ · pᵤ ÷ 16';
      } else {
        const rows = mode === 'bin' ? BITS : D, cw = gw / T, rh = gh / rows;
        for (let u = 0; u < T; u++) {
          const v = vec(u);
          for (let r = 0; r < rows; r++) {
            ctx.fillStyle = color(mode === 'bin' ? 2 * v[r] - 1 : v[r], lo, mid, hi);
            ctx.fillRect(L + u * cw, Tp + r * rh, Math.ceil(cw), Math.ceil(rh));
          }
        }
        ctx.strokeStyle = ink; ctx.lineWidth = 2;
        ctx.strokeRect(L + t * cw, Tp, cw, rows * rh);
        ctx.fillStyle = ink2; ctx.textAlign = 'right';
        const lab = mode === 'bin' ? [0, 1, 2, 3, 4, 5] : [0, 8, 16, 24, 31];
        lab.forEach(r => ctx.fillText(mode === 'bin' ? 'bit ' + r : 'dim ' + r, L - 4, Tp + r * rh + rh / 2 + 3.5));
        ctx.textAlign = 'center';
        [0, 10, 20, 30, 40, 49].forEach(u => ctx.fillText(String(u), L + u * cw + cw / 2, Tp + gh + 13));
        $('.cap').textContent = mode === 'bin' ? 'columns: positions; 1 orange, 0 blue' : 'columns: positions; rows: dimensions';
      }
      $('.lo').textContent = mode === 'sin' ? '−1' : '0';
      $('.hi').textContent = mode === 'dot' ? '16' : (mode === 'bin' ? '1' : '+1');
      $('.key i').style.background = mode === 'dot'
        ? `linear-gradient(90deg, rgb(${mid}), rgb(${hi}))`
        : `linear-gradient(90deg, rgb(${lo}), rgb(${mid}), rgb(${hi}))`;
      // metrics
      el.querySelector(`output[for="${id}-t"]`).textContent = t;
      const a = vec(t), b1 = vec(t + 1), b10 = vec(t + 10);
      $('.m1').textContent = mode === 'bin' ? 'Length ‖bₜ‖' : 'Length ‖pₜ‖';
      $('.v1').textContent = f3(Math.sqrt(dot(a, a)));
      $('.v2').textContent = f3(dist(a, b1));
      $('.v3').textContent = f3(dist(a, b10));
      if (mode === 'sin') {
        say.innerHTML = `Position <b>${t}</b>: the fast dimensions at the top change from column to column, the slow ones at the bottom barely move. Move the slider: the length stays <b>4.000</b> (= √(d/2)) and the distance to the next position stays <b>${f3(dist(a, b1))}</b> for <b>every</b> t.`;
      } else if (mode === 'bin') {
        const flips = a.reduce((s, v, k) => s + (v !== b1[k] ? 1 : 0), 0);
        say.innerHTML = `Position <b>${t}</b> is <b>${a.slice().reverse().join('')}</b> in binary, <b>${t + 1}</b> is <b>${b1.slice().reverse().join('')}</b>: <b>${flips}</b> bit${flips === 1 ? '' : 's'} flip. The length and the distances jump from one t to the next (try t = 7, 15, 31). The sinusoids are the smooth version of this counter.`;
      } else {
        say.innerHTML = `Row <b>${t}</b> holds p<sub>${t}</sub> · p<sub>s</sub> for every s. It is largest on the diagonal (16) and falls off on both sides. Every diagonal has one color: the dot product depends only on the offset s − t, so p<sub>10</sub> · p<sub>13</sub> = p<sub>40</sub> · p<sub>43</sub>.`;
      }
    }
    el.querySelectorAll('[data-m]').forEach(b => b.addEventListener('click', () => {
      mode = b.dataset.m;
      el.querySelectorAll('[data-m]').forEach(x => x.setAttribute('aria-pressed', String(x === b)));
      draw();
    }));
    tIn.addEventListener('input', draw);
    cv.addEventListener('click', e => {
      const r = cv.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
      const w = r.width, h = r.height, L = 40, B = 20, Tp = 4, gw = w - L - 4, gh = h - B - Tp;
      let t;
      if (mode === 'dot') { const cs = Math.min(gw / T, gh / T); t = Math.floor((y - Tp) / cs); }
      else t = Math.floor((x - L) / (gw / T));
      if (t >= 0 && t < T) { tIn.value = t; draw(); }
    });
    const offTheme = G() && G().onTheme ? G().onTheme(draw) : null;
    draw();
    return { redraw: draw, onSlide: draw, destroy() { offTheme && offTheme(); } };
  };

  /* ====================================================================
     c11clock: each (sin, cos) pair is a clock hand
     ==================================================================== */
  const PAIRS = [0, 2, 4, 6], PC = ['p-blue', 'p-teal', 'p-gold', 'p-purple'];
  W.c11clock = function (el) {
    const id = 'c11k-' + (++uid);
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Four clocks')}</b><span class="mini">pairs 0, 2, 4, 6 of d = 32</span></div>
      <div class="c11-wrap c11-ck">
        <svg viewBox="0 0 720 214" role="img" aria-label="Four clocks. Each hand points at (sin, cos) of one pair of dimensions and turns by omega for each step in position: fast, slower, slower still, very slow. A dashed hand shows the position t plus k."></svg>
        <div class="ctls">
          <div class="ctl"><div class="r"><label for="${id}-t">Position t</label><output for="${id}-t"></output></div><input type="range" id="${id}-t" min="0" max="99" step="1" value="0"></div>
          <div class="ctl"><div class="r"><label for="${id}-k">Shift k (dashed hand at t + k)</label><output for="${id}-k"></output></div><input type="range" id="${id}-k" min="0" max="10" step="1" value="3"></div>
          <div class="btns"><button class="btn primary" type="button" data-a="play">Play</button><button class="btn" type="button" data-a="replay">Replay</button></div>
        </div>
        <div class="say" aria-live="polite"></div>
      </div>`;
    const $ = s => el.querySelector(s), svg = $('svg'), tIn = $(`#${id}-t`), kIn = $(`#${id}-k`), say = $('.say');
    const playB = $('[data-a=play]');
    let timer = 0;
    const R = 62, cy = 92;
    function hand(cx, a, r) { return [cx + r * Math.sin(a), cy - r * Math.cos(a)]; }
    function draw() {
      const t = +tIn.value, k = +kIn.value, p = [];
      PAIRS.forEach((i, c) => {
        const cx = 90 + c * 180, w = omega(i), a0 = w * t, a1 = w * (t + k);
        p.push(`<g class="${PC[c]}"><circle class="pf" cx="${cx}" cy="${cy}" r="${R}" style="fill-opacity:.55"/>`);
        for (let m = 0; m < 12; m++) {
          const [x1, y1] = hand(cx, m * Math.PI / 6, R - 5), [x2, y2] = hand(cx, m * Math.PI / 6, R);
          p.push(`<line class="ax" x1="${x1.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}"/>`);
        }
        if (k > 0) {
          const rr = 24, [sx, sy] = hand(cx, a0, rr), [ex, ey] = hand(cx, a1, rr), turn = w * k;
          const big = (turn % (2 * Math.PI)) > Math.PI ? 1 : 0;
          if (turn % (2 * Math.PI) > 0.02) p.push(`<path class="ps" d="M${sx.toFixed(1)},${sy.toFixed(1)} A${rr},${rr} 0 ${big} 1 ${ex.toFixed(1)},${ey.toFixed(1)}" style="stroke-width:2"/>`);
          const [gx, gy] = hand(cx, a1, R - 9);
          p.push(`<line class="ps" x1="${cx}" y1="${cy}" x2="${gx.toFixed(1)}" y2="${gy.toFixed(1)}" style="stroke-width:2.4;stroke-dasharray:5 4;opacity:.8"/>`);
        }
        const [hx, hy] = hand(cx, a0, R - 9);
        p.push(`<line class="ps" x1="${cx}" y1="${cy}" x2="${hx.toFixed(1)}" y2="${hy.toFixed(1)}" style="stroke-width:4;stroke-linecap:round"/><circle class="pd" cx="${cx}" cy="${cy}" r="4"/>`);
        p.push(`<text class="pt" x="${cx}" y="${cy + R + 20}" text-anchor="middle" style="font:700 13px var(--ui)">pair ${i}: ω = ${w.toPrecision(3).replace(/\.?0+$/, '')}</text>`);
        p.push(`<text x="${cx}" y="${cy + R + 37}" text-anchor="middle" style="font:500 12px var(--mono);fill:var(--ink-2)">(${f2(Math.sin(a0))}, ${f2(Math.cos(a0))})</text></g>`);
      });
      svg.innerHTML = p.join('');
      el.querySelector(`output[for="${id}-t"]`).textContent = t;
      el.querySelector(`output[for="${id}-k"]`).textContent = k;
      const turns = PAIRS.map(i => (omega(i) * k).toFixed(2)).join(', ');
      say.innerHTML = `Each hand is one (sin, cos) pair of p<sub>${t}</sub>; together the eight numbers under the clocks are part of the vector. ` +
        (k ? `Going from t to t + ${k} turns the hands by <b>${turns}</b> radians: the same turn from <b>any</b> t. A shift is a rotation.` : 'Set a shift k to see where the hands go next.');
    }
    let introDone = false;              // the first run, 0 -> 24, starts when the clocks are first seen (notes) or shown (slides)
    function stop() { if (timer) { clearInterval(timer); timer = 0; } playB.textContent = 'Play'; }
    function play(from, until) {
      stop();
      if (from != null) tIn.value = from;
      if (reduced()) { tIn.value = until || 24; introDone = true; draw(); return; }
      playB.textContent = 'Pause';
      timer = setInterval(() => {
        if (!el.offsetParent) { stop(); return; }            // hidden: stop; an unfinished intro runs again next time
        const t = +tIn.value + 1;
        if (t > (until || 99)) { stop(); if (until) introDone = true; return; }
        tIn.value = t; draw();
      }, 160);
    }
    function intro() { if (!introDone && !timer && el.offsetParent) play(0, 24); }
    playB.addEventListener('click', () => { introDone = true; timer ? stop() : play(+tIn.value >= 99 ? 0 : null); });
    $('[data-a=replay]').addEventListener('click', () => { introDone = true; play(0); });
    tIn.addEventListener('input', () => { introDone = true; stop(); draw(); });
    kIn.addEventListener('input', draw);
    draw();
    const io = whenSeen(el, intro);
    return { redraw: draw, onSlide() { draw(); intro(); }, destroy() { stop(); io.disconnect(); } };
  };

  /* ====================================================================
     c11rope: rotary position embedding in 2D
     ==================================================================== */
  const THETA = 0.5, Q0 = [1.0, 0.2], K0 = [0.75, 0.55];
  W.c11rope = function (el) {
    const id = 'c11r-' + (++uid);
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Rotate the query and the key')}</b><span class="mini">θ = 0.5 radian per position</span></div>
      <div class="bench-b c11-rp">
        <div><svg viewBox="0 0 360 300" role="img" aria-label="A plane with the unit circle. The query arrow is turned by m times theta and the key arrow by n times theta; the arc between them is the angle that sets the score."></svg></div>
        <div class="panel">
          <div class="ctl"><div class="r"><label for="${id}-m">Query position m</label><output for="${id}-m"></output></div><input type="range" id="${id}-m" min="0" max="12" step="1" value="3"></div>
          <div class="ctl"><div class="r"><label for="${id}-n">Key position n</label><output for="${id}-n"></output></div><input type="range" id="${id}-n" min="0" max="12" step="1" value="1"></div>
          <div class="btns"><button class="btn primary" type="button" data-a="shift">Shift both by +1</button><button class="btn" type="button" data-a="reset">Reset</button></div>
          <div class="metrics"><div><span>m − n</span><b class="v1">–</b></div><div><span>Score qₘ · kₙ</span><b class="v2">–</b></div><div><span>At (m − n, 0)</span><b class="v3">–</b></div></div>
          <div class="say" aria-live="polite"></div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s), svg = $('svg'), mIn = $(`#${id}-m`), nIn = $(`#${id}-n`), say = $('.say');
    const cx = 180, cy = 150, S = 118;
    const P = v => [cx + S * v[0], cy - S * v[1]];
    function arrow(v, cls, label) {
      const [x, y] = P(v), a = Math.atan2(cy - y, x - cx), hl = 11;
      const h1 = [x - hl * Math.cos(a - 0.4), y + hl * Math.sin(a - 0.4)], h2 = [x - hl * Math.cos(a + 0.4), y + hl * Math.sin(a + 0.4)];
      const [lx, ly] = P([v[0] * 1.2, v[1] * 1.2]);
      return `<g class="${cls}"><line class="ps" x1="${cx}" y1="${cy}" x2="${x.toFixed(1)}" y2="${y.toFixed(1)}" style="stroke-width:3.2"/>` +
        `<path class="pd" d="M${x.toFixed(1)},${y.toFixed(1)} L${h1[0].toFixed(1)},${h1[1].toFixed(1)} L${h2[0].toFixed(1)},${h2[1].toFixed(1)} Z"/>` +
        `<text class="pt" x="${lx.toFixed(1)}" y="${(ly + 5).toFixed(1)}" text-anchor="middle" style="font:700 14px var(--ui)">${label}</text></g>`;
    }
    function draw() {
      const m = +mIn.value, n = +nIn.value;
      const q = rot(Q0, m * THETA), k = rot(K0, n * THETA), s = dot(q, k);
      const s0 = dot(rot(Q0, (m - n) * THETA), K0);
      const aq = Math.atan2(q[1], q[0]), ak = Math.atan2(k[1], k[0]);
      let da = aq - ak; while (da > Math.PI) da -= 2 * Math.PI; while (da < -Math.PI) da += 2 * Math.PI;
      const rr = 34, steps = 24, arc = [];
      for (let j = 0; j <= steps; j++) { const a = ak + da * j / steps; arc.push(`${(cx + rr * Math.cos(a)).toFixed(1)},${(cy - rr * Math.sin(a)).toFixed(1)}`); }
      svg.innerHTML =
        `<line class="ax" x1="20" y1="${cy}" x2="340" y2="${cy}"/><line class="ax" x1="${cx}" y1="14" x2="${cx}" y2="286"/>` +
        `<circle class="ax" cx="${cx}" cy="${cy}" r="${S}" style="stroke-dasharray:3 4"/>` +
        `<g class="p-slate"><polyline class="ps" points="${arc.join(' ')}" style="stroke-width:2.4"/></g>` +
        arrow(k, 'p-gold', 'kₙ') + arrow(q, 'p-blue', 'qₘ') +
        `<text x="14" y="290" style="font:500 12px var(--ui);fill:var(--ink-2)">q = (1, 0.2) turned by ${m}θ, k = (0.75, 0.55) turned by ${n}θ</text>`;
      el.querySelector(`output[for="${id}-m"]`).textContent = m;
      el.querySelector(`output[for="${id}-n"]`).textContent = n;
      $('.v1').textContent = String(m - n).replace('-', '−');
      $('.v2').textContent = f3(s);
      $('.v3').textContent = f3(s0);
      say.innerHTML = `Turning both arrows changes where they point, but only the angle <b>between</b> them sets the score. That angle is the original angle plus (m − n)θ = <b>${f2((m - n) * THETA)}</b> rad, so the score is <b>${f3(s)}</b> for every pair with m − n = ${String(m - n).replace('-', '−')}. Press "Shift both".`;
    }
    mIn.addEventListener('input', draw); nIn.addEventListener('input', draw);
    $('[data-a=shift]').addEventListener('click', () => {
      if (+mIn.value >= 12 || +nIn.value >= 12) { const d = Math.min(+mIn.value, +nIn.value); mIn.value = +mIn.value - d; nIn.value = +nIn.value - d; }
      else { mIn.value = +mIn.value + 1; nIn.value = +nIn.value + 1; }
      draw();
    });
    $('[data-a=reset]').addEventListener('click', () => { mIn.value = 3; nIn.value = 1; draw(); });
    draw();
    return { redraw: draw };
  };
})();
