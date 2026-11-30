/* Chapter 2 simulations, second file: c2lowrank (2.2), c2lln and c2galton (2.4).
   The math is in plain functions on C2B (no DOM), so it can be checked with node:
     const C2B = require('./site/js/widgets-ch02b.js');
   Contract: Widgets.NAME(el, ctx) -> { redraw(), onSlide?(), destroy?() } */
(function () {
  'use strict';
  const M = {};

  /* ---------- the 40 × 40 test image of 2.2 (same formula as the Python cell c02-s02-lowrank-img) ---------- */
  M.image = function (n) {
    n = n || 40;
    const img = [];
    for (let i = 0; i < n; i++) {
      const Y = -1 + 2 * i / (n - 1), row = [];
      for (let j = 0; j < n; j++) {
        const X = -1 + 2 * j / (n - 1);
        row.push(Math.exp(-((X + 0.4) ** 2 + (Y + 0.3) ** 2) / 0.08)
          + 0.7 * Math.exp(-((X - 0.45) ** 2 + (Y - 0.35) ** 2) / 0.15)
          + 0.3 * (X + Y > 0.2 ? 1 : 0));
      }
      img.push(row);
    }
    return img;
  };

  /* ---------- symmetric eigen-decomposition by cyclic Jacobi rotations ---------- */
  M.eigSym = function (S) {
    const n = S.length, A = S.map(r => r.slice()), V = [];
    for (let i = 0; i < n; i++) { V.push(new Array(n).fill(0)); V[i][i] = 1; }
    for (let sweep = 0; sweep < 60; sweep++) {
      let off = 0;
      for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += A[p][q] * A[p][q];
      if (off < 1e-22) break;
      for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) {
        if (Math.abs(A[p][q]) < 1e-15) continue;
        const th = (A[q][q] - A[p][p]) / (2 * A[p][q]);
        const t = Math.sign(th || 1) / (Math.abs(th) + Math.sqrt(th * th + 1)), c = 1 / Math.sqrt(t * t + 1), s = t * c;
        for (let k = 0; k < n; k++) {
          const akp = A[k][p], akq = A[k][q];
          A[k][p] = c * akp - s * akq; A[k][q] = s * akp + c * akq;
        }
        for (let k = 0; k < n; k++) {
          const apk = A[p][k], aqk = A[q][k];
          A[p][k] = c * apk - s * aqk; A[q][k] = s * apk + c * aqk;
        }
        for (let k = 0; k < n; k++) {
          const vkp = V[k][p], vkq = V[k][q];
          V[k][p] = c * vkp - s * vkq; V[k][q] = s * vkp + c * vkq;
        }
      }
    }
    const order = A.map((r, i) => i).sort((a, b) => A[b][b] - A[a][a]);
    return { values: order.map(i => A[i][i]), vectors: order.map(i => V.map(r => r[i])) };
  };

  /* ---------- SVD of a square matrix through the eigenvectors of AᵀA ---------- */
  M.svd = function (A) {
    const n = A.length, AtA = [];
    for (let i = 0; i < n; i++) { AtA.push([]); for (let j = 0; j < n; j++) { let s = 0; for (let k = 0; k < n; k++) s += A[k][i] * A[k][j]; AtA[i].push(s); } }
    const E = M.eigSym(AtA), s = E.values.map(v => Math.sqrt(Math.max(0, v))), V = E.vectors;
    const U = V.map((v, idx) => { const u = A.map(row => row.reduce((acc, a, k) => acc + a * v[k], 0)); const nrm = s[idx] > 1e-12 ? s[idx] : 1; return u.map(x => x / nrm); });
    return { s, U, V };   // U[i], V[i] are the i-th singular vectors
  };
  M.rankK = function (svd, k, n) {
    const out = [];
    for (let i = 0; i < n; i++) { const row = new Array(n).fill(0); out.push(row); }
    for (let r = 0; r < k; r++) { const s = svd.s[r], u = svd.U[r], v = svd.V[r]; for (let i = 0; i < n; i++) { const su = s * u[i]; for (let j = 0; j < n; j++) out[i][j] += su * v[j]; } }
    return out;
  };
  // seeded generator (mulberry32) so every reader sees the same rolls
  M.rng = function (seed) { let a = seed >>> 0; return () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; };
  M.runningMeans = function (seed, n) { const r = M.rng(seed), out = []; let s = 0; for (let i = 1; i <= n; i++) { s += 1 + Math.floor(r() * 6); out.push(s / i); } return out; };
  M.binom = (n, k, p) => { let c = 1; for (let i = 1; i <= k; i++) c = c * (n - k + i) / i; return c * Math.pow(p, k) * Math.pow(1 - p, n - k); };
  M.frob = A => Math.sqrt(A.reduce((acc, r) => acc + r.reduce((a, x) => a + x * x, 0), 0));
  M.relErr = (A, B) => M.frob(A.map((r, i) => r.map((x, j) => x - B[i][j]))) / M.frob(A);

  if (typeof module !== 'undefined' && module.exports) { module.exports = M; return; }

  const W = (window.Widgets = window.Widgets || {}), G = window.GD;
  let uid = 0;
  const esc = s => String(s == null ? '' : s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  function css() {
    if (document.getElementById('c2b-css')) return;
    const st = document.createElement('style'); st.id = 'c2b-css';
    st.textContent = `
.c2b-lede { font: 400 .92em/1.45 var(--ui); color: var(--ink); margin: 0 0 .6em; }
.c2b-imgs { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: .7em; }
.c2b-imgs canvas { width: 100%; display: block; border-radius: .4em; border: 1px solid var(--line); image-rendering: pixelated; }
.c2b-cap { font: 700 .8em/1.25 var(--ui); color: var(--ink); margin-bottom: .3em; }
.c2b-cap span { display: block; font-weight: 500; color: var(--ink-2); }
.c2b-k { color: var(--p-blue); } .c2b-p { color: var(--p-orange); }
.c2b-sv { width: 100%; height: 6.5em; display: block; margin-top: .7em; }
.c2b-run { width: 100%; display: block; max-height: 17em; }
.c2b-note { font: 400 .9em/1.45 var(--ui); color: var(--ink-2); margin: .6em 0; text-transform: none; letter-spacing: 0; }`;
    document.head.appendChild(st);
  }

  /* ===================== c2lowrank ===================== */
  W.c2lowrank = function (el) {
    css();
    const id = 'c2lr' + (++uid), N = 40, KMAX = 20, PER = 2 * N + 1;
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Low-rank approximation')}</b></div>
      <div class="bench-b">
        <div>
          <p class="c2b-lede">The image is a 40 × 40 matrix of brightness values. The SVD splits it into pieces, biggest first. Each piece is one column pattern times one row pattern. Keep the first <i>k</i> pieces and add them up.</p>
          <div class="c2b-imgs">
            <div><div class="c2b-cap">Original<span>1600 numbers</span></div><canvas class="orig" role="img" aria-label="The original 40 by 40 image: a bright blob, a wider dimmer blob and a diagonal edge."></canvas></div>
            <div><div class="c2b-cap c2b-k">First <i>k</i> pieces added<span class="cap"></span></div><canvas class="appr" role="img" aria-label="The sum of the first k pieces, the best approximation that uses k pieces."></canvas></div>
            <div><div class="c2b-cap c2b-p">Piece <i class="pk"></i> alone<span>column × row pattern</span></div><canvas class="piece" role="img" aria-label="The k-th piece by itself: orange where it adds brightness, blue where it removes it."></canvas></div>
          </div>
          <canvas class="c2b-sv" role="img" aria-label="Bar chart of the size of each piece, its singular value; the pieces kept are blue."></canvas>
        </div>
        <div class="panel">
          <div class="ctl"><div class="r"><label for="${id}k">Pieces kept, <i>k</i></label><output id="${id}ko"></output></div><input type="range" id="${id}k" min="1" max="${KMAX}" step="1" value="1"></div>
          <div class="metrics"><div><span>Pieces kept</span><b class="m0">–</b></div><div><span>Numbers stored</span><b class="m1">–</b></div><div><span>Error left</span><b class="m2">–</b></div></div>
          <p class="c2b-note note" aria-live="polite"></p>
          <div class="btns"><button class="btn" data-k="1">1 piece</button><button class="btn" data-k="2">2 pieces</button><button class="btn" data-k="8">8 pieces</button></div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s), slider = $('#' + id + 'k');
    const img = M.image(N), svd = M.svd(img);
    const col = () => ({ bg: G.css('--surface'), ink: G.css('--ink'), ink2: G.css('--ink-2'), keep: G.css('--p-blue'), drop: G.css('--p-slate-soft'), pos: G.css('--p-orange'), neg: G.css('--p-blue'), font: G.css('--ui') || 'sans-serif' });
    const mix = (a, b, t) => `rgb(${a.map((v, i) => Math.round(v + (b[i] - v) * t)).join(',')})`;
    function paint(cv, A, diverging) {
      if (!cv.offsetParent) return;
      const F = G.fit(cv, 1), ctx = F.ctx, w = F.w, c = col(), cell = w / N;
      const bg = G.rgb(c.bg), fg = G.rgb(c.ink), pos = G.rgb(c.pos), neg = G.rgb(c.neg);
      const mx = diverging ? Math.max(1e-9, ...A.map(r => Math.max(...r.map(Math.abs)))) : 1.2;
      ctx.clearRect(0, 0, w, w);
      for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
        const v = A[i][j];
        ctx.fillStyle = diverging ? mix(bg, v >= 0 ? pos : neg, Math.min(1, Math.abs(v) / mx)) : mix(bg, fg, Math.max(0, Math.min(1, v / mx)));
        ctx.fillRect(j * cell, (N - 1 - i) * cell, cell + 0.6, cell + 0.6);
      }
    }
    function bars(k) {
      const cv = $('.c2b-sv'); if (!cv.offsetParent) return;
      const F = G.fit(cv), ctx = F.ctx, w = F.w, h = F.h, c = col(), top = svd.s[0];
      const fs = Math.max(10, Math.min(13, w / 45)), pl = 4, slot = (w - pl * 2) / KMAX, base = h - fs * 1.6, room = base - fs * 1.4;
      ctx.clearRect(0, 0, w, h); ctx.font = `600 ${fs}px ${c.font}`;
      for (let i = 0; i < KMAX; i++) {
        const bh = Math.max(1.5, room * svd.s[i] / top), x = pl + i * slot + slot * 0.15;
        ctx.fillStyle = i < k ? c.keep : c.drop; ctx.fillRect(x, base - bh, slot * 0.7, bh);
        if (i < 3) { ctx.fillStyle = c.ink2; ctx.textAlign = 'center'; ctx.textBaseline = 'bottom'; ctx.fillText(svd.s[i].toFixed(1), x + slot * 0.35, base - bh - 2); }
      }
      ctx.fillStyle = c.ink2; ctx.textAlign = 'left'; ctx.textBaseline = 'bottom';
      ctx.fillText('Size of each piece (σ). Blue = kept.', pl, h);
    }
    function draw() {
      const k = +slider.value, Ak = M.rankK(svd, k, N), err = M.relErr(img, Ak);
      const s = svd.s[k - 1], u = svd.U[k - 1], v = svd.V[k - 1], piece = u.map(ui => v.map(vj => s * ui * vj));
      $('#' + id + 'ko').textContent = k; $('.pk').textContent = k;
      $('.m0').textContent = k;
      $('.m1').textContent = (k * PER) + ' of 1600';
      $('.m2').textContent = (100 * err).toFixed(1) + '%';
      $('.cap').textContent = (k * PER) + ' numbers';
      $('.note').textContent = k === 1 ? 'One piece is a single column pattern times a single row pattern, so it can only draw a blurry cross.'
        : k === 2 ? 'Two pieces already show both blobs, from 162 numbers instead of 1600. The diagonal edge is still blurred.'
          : k < 8 ? 'Each new piece is smaller than the last and adds less. The diagonal edge, which is not lined up with rows or columns, needs many pieces.'
            : 'The small pieces left out are what the error is made of: the dropped singular values.';
      paint($('.orig'), img); paint($('.appr'), Ak); paint($('.piece'), piece, true); bars(k);
    }
    slider.addEventListener('input', draw);
    el.querySelectorAll('[data-k]').forEach(b => (b.onclick = () => { slider.value = b.dataset.k; draw(); }));
    draw();
    return { redraw: draw, onSlide: draw };
  };

  /* ===================== c2lln: running averages of die rolls settle on 3.5 ===================== */
  function whenSeen(el, cb) {
    if (!('IntersectionObserver' in window)) { cb(); return { disconnect() {} }; }
    const io = new IntersectionObserver(es => { if (es.some(e => e.isIntersecting)) { io.disconnect(); cb(); } }, { threshold: 0.35 });
    io.observe(el); return io;
  }
  W.c2lln = function (el) {
    css();
    const N = 1000, MU = 3.5, SD = Math.sqrt(35 / 12), SEEDS = [11, 23, 37], COLS = ['--p-blue', '--p-orange', '--p-green'];
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Running averages')}</b></div>
      <div class="bench-b">
        <div><canvas class="c2b-run" role="img" aria-label="Three running averages of fair die rolls, plotted against the number of rolls on a log scale from 1 to 1000. All three start far from 3.5 and settle inside a shaded funnel of width two standard errors that narrows like one over the square root of n."></canvas></div>
        <div class="panel">
          <div class="metrics"><div><span>Rolls n</span><b class="m0">–</b></div><div><span>Worst of 3</span><b class="m1">–</b></div><div><span>2σ/√n</span><b class="m2">–</b></div></div>
          <p class="c2b-note">Each line is one person rolling a fair die and keeping the average so far. The shaded funnel is 3.5 ± 2σ/√n: it narrows by half each time n grows four times.</p>
          <div class="btns"><button class="btn primary" data-a="play">Replay</button><button class="btn" data-a="end">Show the end</button></div>
        </div>
      </div>`;
    const $ = q => el.querySelector(q), cv = $('.c2b-run');
    const runs = SEEDS.map(sd => M.runningMeans(sd, N));
    let t = N, raf = 0, last = 0, seen = null;
    const lx = (n, x0, w) => x0 + Math.log10(n) / 3 * w;
    function draw() {
      const k = Math.max(1, Math.round(t));
      $('.m0').textContent = k;
      $('.m1').textContent = '±' + Math.max.apply(null, runs.map(r => Math.abs(r[k - 1] - MU))).toFixed(2);
      $('.m2').textContent = '±' + (2 * SD / Math.sqrt(k)).toFixed(2);
      if (!cv.offsetParent) return;
      const F = G.fit(cv, 1.9), ctx = F.ctx, w = F.w, h = F.h, fs = Math.max(10, Math.min(13, w / 42));
      const x0 = fs * 2.6, x1 = w - 8, y0 = 6, y1 = h - fs * 3, lo = 1, hi = 6, Y = v => y1 - (v - lo) / (hi - lo) * (y1 - y0), XW = x1 - x0;
      ctx.clearRect(0, 0, w, h);
      ctx.font = `600 ${fs}px ${G.css('--ui') || 'sans-serif'}`;
      // funnel
      ctx.beginPath();
      for (let n = 1; n <= N; n *= 1.05) ctx.lineTo(lx(n, x0, XW), Y(Math.min(hi, MU + 2 * SD / Math.sqrt(n))));
      for (let n = N; n >= 1; n /= 1.05) ctx.lineTo(lx(n, x0, XW), Y(Math.max(lo, MU - 2 * SD / Math.sqrt(n))));
      ctx.closePath(); ctx.fillStyle = G.css('--p-slate-soft'); ctx.fill();
      // axes and ticks
      ctx.strokeStyle = G.css('--gray'); ctx.lineWidth = 1.2; ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x0, y1); ctx.lineTo(x1, y1); ctx.stroke();
      ctx.fillStyle = G.css('--ink-2'); ctx.textAlign = 'center'; ctx.textBaseline = 'top';
      [1, 10, 100, 1000].forEach(n => { ctx.textAlign = n === 1000 ? 'right' : 'center'; ctx.fillText(String(n), lx(n, x0, XW), y1 + 4); });
      ctx.textAlign = 'center';
      ctx.fillText('number of rolls n (log scale)', x0 + XW / 2, y1 + fs * 1.6);
      ctx.textAlign = 'right'; ctx.textBaseline = 'middle'; [1, 2, 3, 4, 5, 6].forEach(v => ctx.fillText(String(v), x0 - 5, Y(v)));
      ctx.strokeStyle = G.css('--p-gold'); ctx.setLineDash([6, 4]); ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(x0, Y(MU)); ctx.lineTo(x1, Y(MU)); ctx.stroke(); ctx.setLineDash([]);
      ctx.fillStyle = G.css('--p-gold'); ctx.textAlign = 'right'; ctx.textBaseline = 'bottom'; ctx.fillText('μ = 3.5', x1, Y(MU) - 3);
      runs.forEach((r, j) => {
        ctx.strokeStyle = G.css(COLS[j]); ctx.lineWidth = 2.2; ctx.beginPath();
        for (let n = 1; n <= k; n++) { const X = lx(n, x0, XW), V = Y(r[n - 1]); n === 1 ? ctx.moveTo(X, V) : ctx.lineTo(X, V); }
        ctx.stroke();
        ctx.fillStyle = G.css(COLS[j]); ctx.beginPath(); ctx.arc(lx(k, x0, XW), Y(r[k - 1]), 3.6, 0, 7); ctx.fill();
      });
    }
    const stop = () => { if (raf) cancelAnimationFrame(raf); raf = 0; };
    function play() {
      stop();
      if (G.reducedMotion()) { t = N; draw(); return; }
      t = 1; last = 0;
      const secs = 5, step = ts => {
        if (!cv.offsetParent) { stop(); return; }
        if (!last) last = ts;
        const dt = (ts - last) / 1000; last = ts;
        t = Math.min(N, Math.pow(10, Math.log10(Math.max(1, t)) + dt * 3 / secs));   // even speed on the log axis
        draw();
        raf = t < N ? requestAnimationFrame(step) : 0;
      };
      raf = requestAnimationFrame(step);
    }
    $('[data-a=play]').onclick = play;
    $('[data-a=end]').onclick = () => { stop(); t = N; draw(); };
    draw();
    seen = whenSeen(el, () => { if (!G.reducedMotion()) play(); });
    return { redraw: draw, onSlide: draw, destroy() { stop(); seen && seen.disconnect(); } };
  };
  /* ===================== c2galton: a peg board turns coin flips into a bell ===================== */
  W.c2galton = function (el) {
    css();
    const ROWS = 10, N = 400, BINS = ROWS + 1;
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'A peg board')}</b></div>
      <div class="bench-b">
        <div><canvas class="c2b-run c2b-gal" role="img" aria-label="Balls fall through ten rows of pegs. At each peg a ball goes left or right with equal chance. The bins at the bottom fill into a bell shape that matches the binomial distribution with n = 10 and p = 0.5."></canvas></div>
        <div class="panel">
          <div class="metrics"><div><span>Balls</span><b class="m0">–</b></div><div><span>Middle bin</span><b class="m1">–</b></div><div><span>Expected</span><b class="m2">–</b></div></div>
          <p class="c2b-note">Each ball makes 10 left-or-right bounces, like 10 coin flips. Its bin is the number of rights. Many small random pushes add up to a bell: the binomial distribution, which the dashed curve shows, is already close to normal.</p>
          <div class="btns"><button class="btn primary" data-a="play">Replay</button><button class="btn" data-a="end">Show the end</button></div>
        </div>
      </div>`;
    const $ = q => el.querySelector(q), cv = $('canvas');
    const rnd = M.rng(2027), paths = Array.from({ length: N }, () => Array.from({ length: ROWS }, () => (rnd() < 0.5 ? 0 : 1)));
    const finalBin = paths.map(pt => pt.reduce((a, b) => a + b, 0)), expect = Array.from({ length: BINS }, (_, k) => N * M.binom(ROWS, k, 0.5));
    let t = N + ROWS + 2, raf = 0, last = 0, seen = null;   // t: time in ball-steps; ball i starts at step i * 0.9
    const GAP = 0.9;
    function draw() {
      const done = Math.max(0, Math.min(N, Math.floor((t - ROWS) / GAP) + 1)), counts = new Array(BINS).fill(0);
      for (let i = 0; i < done; i++) counts[finalBin[i]]++;
      $('.m0').textContent = done; $('.m1').textContent = counts[5]; $('.m2').textContent = (N * M.binom(ROWS, 5, 0.5)).toFixed(0);
      if (!cv.offsetParent) return;
      const F = G.fit(cv, 1.25), ctx = F.ctx, w = F.w, h = F.h, fs = Math.max(10, Math.min(13, w / 40));
      const font = G.css('--ui') || 'sans-serif', ink2 = G.css('--ink-2'), peg = G.css('--gray'), ball = G.css('--p-blue'), bar = G.css('--p-teal'), curve = G.css('--p-orange');
      ctx.clearRect(0, 0, w, h);
      const top = fs * 1.2, pegH = h * 0.48, dx = w / (BINS + 1), dy = pegH / ROWS, cx = w / 2;
      const px = (row, rights) => cx + (rights - row / 2) * dx, py = row => top + row * dy;
      ctx.fillStyle = peg; for (let r = 0; r < ROWS; r++) for (let k = 0; k <= r; k++) { ctx.beginPath(); ctx.arc(px(r, k), py(r), Math.max(1.6, dx * 0.07), 0, 7); ctx.fill(); }
      const binTop = top + pegH + fs * 0.6, base = h - fs * 1.6, room = base - binTop, peak = expect[5] * 1.18;
      ctx.strokeStyle = G.css('--line'); ctx.lineWidth = 1;
      for (let k = 0; k <= BINS; k++) { const x = cx + (k - BINS / 2) * dx; ctx.beginPath(); ctx.moveTo(x, binTop); ctx.lineTo(x, base); ctx.stroke(); }
      for (let k = 0; k < BINS; k++) { const x = cx + (k - BINS / 2) * dx, bh = room * counts[k] / peak; ctx.fillStyle = bar; ctx.globalAlpha = 0.85; ctx.fillRect(x + 2, base - bh, dx - 4, bh); ctx.globalAlpha = 1; }
      ctx.strokeStyle = curve; ctx.lineWidth = 2; ctx.setLineDash([5, 4]); ctx.beginPath();
      expect.forEach((e, k) => { const x = cx + (k - BINS / 2 + 0.5) * dx, y = base - room * (e * Math.min(1, done / N)) / peak; k ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }); ctx.stroke(); ctx.setLineDash([]);
      ctx.strokeStyle = G.css('--gray'); ctx.beginPath(); ctx.moveTo(cx - BINS / 2 * dx, base); ctx.lineTo(cx + BINS / 2 * dx, base); ctx.stroke();
      ctx.fillStyle = ink2; ctx.font = `600 ${fs}px ${font}`; ctx.textAlign = 'center'; ctx.textBaseline = 'top';
      for (let k = 0; k < BINS; k++) ctx.fillText(String(k), cx + (k - BINS / 2 + 0.5) * dx, base + 3);
      ctx.textAlign = 'left'; ctx.textBaseline = 'alphabetic'; ctx.fillText('number of rights', 4, h - 2);
      // balls in flight
      ctx.fillStyle = ball;
      for (let i = done; i < N; i++) {
        const s0 = t - i * GAP; if (s0 < 0) break; if (s0 > ROWS) continue;
        const r = Math.floor(s0), f = s0 - r, rights = paths[i].slice(0, r).reduce((a, b) => a + b, 0);
        const x0 = r === 0 ? cx : px(r - 1 >= 0 ? r : 0, rights), x1 = px(Math.min(ROWS - 1, r + 1) === r + 1 ? r + 1 : r, rights + (paths[i][r] || 0));
        const xa = r === 0 ? cx : cx + (rights - r / 2) * dx, xb = cx + (rights + (paths[i][r] || 0) - (r + 1) / 2) * dx;
        const x = xa + (xb - xa) * f, y = py(r) - dy * 0.55 + dy * f;
        ctx.beginPath(); ctx.arc(x, y, Math.max(2, dx * 0.12), 0, 7); ctx.fill();
      }
    }
    const stop = () => { if (raf) cancelAnimationFrame(raf); raf = 0; };
    function play() {
      stop();
      if (G.reducedMotion()) { t = N * GAP + ROWS + 2; draw(); return; }
      t = 0; last = 0;
      const step = ts => {
        if (!cv.offsetParent) { stop(); return; }
        if (!last) last = ts;
        const dt = Math.min(0.05, (ts - last) / 1000); last = ts;
        t += dt * (t < 40 ? 14 : 60);        // slow at first, so single balls can be followed, then fast
        draw();
        raf = t < N * GAP + ROWS + 1 ? requestAnimationFrame(step) : 0;
      };
      raf = requestAnimationFrame(step);
    }
    $('[data-a=play]').onclick = play;
    $('[data-a=end]').onclick = () => { stop(); t = N * GAP + ROWS + 2; draw(); };
    t = N * GAP + ROWS + 2; draw();
    seen = whenSeen(el, () => { if (!G.reducedMotion()) play(); });
    return { redraw: draw, onSlide: draw, destroy() { stop(); seen && seen.disconnect(); } };
  };
})();
