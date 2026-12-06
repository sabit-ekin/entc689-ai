/* Optimizer arena (#play-optimize): seven optimizers race on famous loss surfaces, on a contour map or a
   rotatable 3-D surface, with a loss chart and a leaderboard. Click any step to see its update with the numbers;
   hover the map to read the gradient and curvature there. Paths come from optimize-algo.js (tested in node). */
(function () {
  'use strict';
  const M = window.PGM, A = window.PGA.optimize, T = PG.tex, F = PG.fmt;
  const KEYS = ['gd', 'momentum', 'nesterov', 'adagrad', 'rmsprop', 'adam', 'newton'];
  const COLOR = { gd: 'slate', momentum: 'blue', nesterov: 'purple', adagrad: 'green', rmsprop: 'orange', adam: 'rose', newton: 'gold' };
  const NOISE = { bowl: 1, rosenbrock: 20, beale: 5, himmelblau: 20, saddle: 0.5, rastrigin: 20, linreg: 0 };
  const RULE = {
    gd: '\\theta_k=\\theta_{k-1}-\\eta\\,g_k',
    momentum: 'v_k=\\mu v_{k-1}+g_k,\\quad \\theta_k=\\theta_{k-1}-\\eta\\,v_k',
    nesterov: 'v_k=\\mu v_{k-1}+g_k,\\quad \\theta_k=\\theta_{k-1}-\\eta\\,(g_k+\\mu v_k)',
    adagrad: 's_k=s_{k-1}+g_k^2,\\quad \\theta_k=\\theta_{k-1}-\\frac{\\eta\\,g_k}{\\sqrt{s_k}+\\epsilon}',
    rmsprop: 's_k=\\rho s_{k-1}+(1-\\rho)g_k^2,\\quad \\theta_k=\\theta_{k-1}-\\frac{\\eta\\,g_k}{\\sqrt{s_k}+\\epsilon}',
    adam: ['m_k=\\beta_1m_{k-1}+(1-\\beta_1)g_k,\\quad v_k=\\beta_2v_{k-1}+(1-\\beta_2)g_k^2', '\\theta_k=\\theta_{k-1}-\\frac{\\eta\\,\\hat m_k}{\\sqrt{\\hat v_k}+\\epsilon},\\quad \\hat m_k=\\frac{m_k}{1-\\beta_1^k},\\ \\hat v_k=\\frac{v_k}{1-\\beta_2^k}'],
    newton: '\\theta_k=\\theta_{k-1}-\\eta\\,(H_k+\\lambda I)^{-1}g_k'
  };
  const WHY = {
    gd: 'Step straight downhill, by the same multiple η of the gradient everywhere. Simple, but slow in narrow valleys: it zig-zags across the steep direction while crawling along the flat one.',
    momentum: 'Keep a running sum v of past gradients (a velocity) and step along it. Consistent directions add up; zig-zags cancel. Too much momentum overshoots.',
    nesterov: 'Like momentum, but the step also looks ahead by adding μ v to the current gradient, which damps overshooting.',
    adagrad: 'Divide each coordinate\'s step by the root of the sum of all its past squared gradients. Steep coordinates get small steps; but the sum only grows, so steps shrink forever.',
    rmsprop: 'Like AdaGrad, but with a decaying average of squared gradients, so the step size can recover when the slope changes.',
    adam: 'Momentum (m) plus RMSProp-style scaling (v), both corrected for starting at zero. Steps are roughly η in size in every coordinate, whatever the gradient\'s scale.',
    newton: 'Use the curvature (the Hessian H) to jump to the minimum of the local quadratic model. One step on a quadratic; attracted to saddles unless damped (here λ is raised until H + λI is positive definite).'
  };

  PG.register('optimize', function (body, api) {
    const P = api.params;
    const st = {
      surf: A.SURF[P.s] ? P.s : 'bowl', kappa: +P.kappa || 10, theta: P.theta != null ? +P.theta : 0.5,
      N: +P.n || 150, t: 0, view: P.view === '3d' ? '3d' : '2d', noise: +P.noise || 0, batch: +P.batch || 8,
      on: new Set((P.on || 'gd,momentum,rmsprop,adam').split(',').filter(k => KEYS.includes(k))),
      lr: {}, mu: P.mu != null ? +P.mu : 0.9, b1: P.b1 != null ? +P.b1 : 0.9, b2: P.b2 != null ? +P.b2 : 0.999, rho: P.rho != null ? +P.rho : 0.9,
      start: P.x0 != null && P.y0 != null ? [+P.x0, +P.y0] : null, yaw: -0.7, pitch: 0.95
    };
    let S = A.surface(st.surf, { kappa: st.kappa, theta: st.theta }), paths = {}, fmin = 0, field = null, dragStart = false, rot = null;

    /* ---------- layout ---------- */
    const L = PG.layout(body);
    L.stage.classList.add('op-stage');
    if (!document.getElementById('op-style')) {
      const s = document.createElement('style'); s.id = 'op-style';
      s.textContent = '.pg-stage.op-stage{display:grid;grid-template-columns:minmax(0,1fr);grid-template-rows:minmax(0,1fr) 12.5em;gap:.6em}.op-side{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.15fr);gap:.6em;min-height:0}.op-board{font:400 .78em var(--ui);background:var(--surface);border:1px solid var(--line);border-radius:8px;padding:.4em .6em;overflow:auto}.op-board table{width:100%;border-collapse:collapse}.op-board th{font-weight:700;color:var(--ink-2);text-align:left;padding:.2em .3em;vertical-align:bottom}.op-board td{padding:.2em .3em;font-family:var(--mono);font-size:.95em}.op-board tr+tr td{border-top:1px solid var(--line)}.op-board i{display:inline-block;width:.75em;height:.75em;border-radius:50%;background:var(--c);margin-right:.35em;vertical-align:-.05em}.op-opt .ctl{padding-left:1.6em}.op-sw{display:inline-block;width:.8em;height:.8em;border-radius:50%;background:var(--c)}@media (max-width:760px){.pg-stage.op-stage{grid-template-rows:auto auto}.pg-stage.op-stage .op-map{min-height:72vw}.op-side{grid-template-columns:1fr}.op-side .pg-cv{min-height:50vw}}';
      document.head.appendChild(s);
    }
    const map = PG.canvas(L.stage, { label: 'Loss surface with the optimizer paths', drag: true, cls: 'op-map' });
    const side = PG.el(L.stage, 'div', 'op-side');
    const chart = PG.canvas(side, { label: 'Loss against step for each optimizer', caption: 'Loss above the minimum, log scale' });
    const board = PG.el(side, 'div', 'op-board');

    const gS = PG.ui.group(L.rail, 'Surface');
    PG.ui.select(gS, { label: 'Loss surface', value: st.surf, options: Object.entries(A.SURF).map(([k, s]) => [k, s.name]), onChange: v => { st.surf = v; st.start = null; buildSurfaceControls(); rebuild(true); } });
    const gSx = PG.el(gS, 'div', 'pg-grp-in');
    const segView = PG.ui.seg(gS, { label: 'View', value: st.view, options: [['2d', 'Contour map'], ['3d', '3-D surface']], onChange: v => { st.view = v; save(); draw(); } });
    PG.ui.note(gS, 'Drag the start point (or Shift-click the map) to move it. In 3-D, drag to rotate.');

    const gO = PG.ui.group(L.rail, 'Optimizers');
    const optBox = PG.el(gO, 'div', '');
    const gH = PG.ui.group(L.rail, 'Settings shared by the optimizers');
    PG.ui.slider(gH, { label: 'Momentum μ', min: 0, max: 0.99, step: 0.01, value: st.mu, fmt: v => v.toFixed(2), onInput: v => { st.mu = v; rebuild(); } });
    PG.ui.slider(gH, { label: 'Adam β₁', min: 0, max: 0.99, step: 0.01, value: st.b1, fmt: v => v.toFixed(2), onInput: v => { st.b1 = v; rebuild(); } });
    PG.ui.slider(gH, { label: 'Adam β₂', min: 0.9, max: 0.9999, step: 0.0001, value: st.b2, fmt: v => v.toFixed(4), onInput: v => { st.b2 = v; rebuild(); } });
    PG.ui.slider(gH, { label: 'RMSProp ρ', min: 0, max: 0.999, step: 0.001, value: st.rho, fmt: v => v.toFixed(3), onInput: v => { st.rho = v; rebuild(); } });
    const sN = PG.ui.slider(gH, { label: 'Steps', min: 10, max: 1000, step: 10, value: st.N, onChange: v => { st.N = v; rebuild(true); } });

    const gR = PG.ui.group(L.rail, 'Run');
    const run = PG.runner(gR, {
      speeds: [['Slow', 0.25], ['Normal', 1], ['Fast', 4]], speed: 1,
      step: () => { if (st.t >= st.N) st.t = 0; st.t++; scrub.set(st.t, true); return st.t < st.N; },   // Play at the end replays from step 0
      reset: () => { st.t = 0; scrub.set(0, true); },
      toEnd: () => { st.t = st.N; scrub.set(st.N, true); },
      draw: () => { draw(); insp.refresh(); },
      visible: () => map.visible()
    });
    const scrub = PG.ui.slider(gR, { label: 'Show up to step', min: 0, max: st.N, step: 1, value: st.N, onInput: v => { run.stop(); st.t = v; draw(); insp.refresh(); } });

    function optControls() {
      optBox.innerHTML = '';
      const C = PG.col();
      KEYS.forEach(k => {
        const row = PG.el(optBox, 'div', 'op-opt');
        const chk = PG.ui.check(row, { label: `<span class="op-sw" style="--c:var(--p-${COLOR[k]})"></span> ${A.OPT[k].name}`, value: st.on.has(k), onChange: v => { v ? st.on.add(k) : st.on.delete(k); lrS.el.hidden = !v; rebuild(); } });
        const def = S.lrs[k];
        const lrS = PG.ui.slider(row, { label: 'learning rate η', min: -40, max: 40, step: 1, value: st.lr[k] || def, map: v => +(def * Math.pow(10, v / 20)).toPrecision(2), unmap: v => Math.round(20 * Math.log10(v / def)), fmt: v => String(v), onInput: v => { st.lr[k] = v; rebuild(); } });
        lrS.el.hidden = !st.on.has(k);
        void chk; void C;
      });
    }
    function buildSurfaceControls() {
      gSx.innerHTML = '';
      S = A.surface(st.surf, { kappa: st.kappa, theta: st.theta });
      if (st.surf === 'bowl') {
        PG.ui.slider(gSx, { label: 'Condition number κ', min: 0, max: 40, step: 1, value: st.kappa, map: v => +Math.pow(10, v / 20).toPrecision(2), unmap: v => Math.round(20 * Math.log10(v)), onInput: v => { st.kappa = v; S = A.surface('bowl', { kappa: v, theta: st.theta }); rebuild(true); } });
        PG.ui.slider(gSx, { label: 'Valley angle', min: 0, max: 3.14, step: 0.02, value: st.theta, fmt: v => Math.round(v * 180 / Math.PI) + '°', onInput: v => { st.theta = v; S = A.surface('bowl', { kappa: st.kappa, theta: v }); rebuild(true); } });
      }
      if (st.surf === 'linreg') PG.ui.seg(gSx, { label: 'Batch size (40 = full gradient)', value: String(st.batch), options: [['1', '1'], ['4', '4'], ['8', '8'], ['16', '16'], ['40', '40']], onChange: v => { st.batch = +v; rebuild(); } });
      else PG.ui.slider(gSx, { label: 'Gradient noise σ', min: 0, max: 1, step: 0.02, value: st.noise, fmt: v => F(v * NOISE[st.surf], 2), onInput: v => { st.noise = v; rebuild(); } });
      st.lr = {};
      optControls();
    }

    /* ---------- computing ---------- */
    function rebuild(newField) {
      if (!S) S = A.surface(st.surf, { kappa: st.kappa, theta: st.theta });
      if (!st.start) st.start = S.start.slice();
      const hp = { mu: st.mu, b1: st.b1, b2: st.b2, rho: st.rho, eps: 1e-8, damp: 1e-3 };
      paths = {};
      st.on.forEach(k => { paths[k] = A.run(S, k, st.start, st.N, { lr: st.lr[k] || S.lrs[k], hp, noise: S.stochastic ? 0 : st.noise * NOISE[st.surf], batch: S.stochastic ? st.batch : 0, seed: 7 }); });
      fmin = Math.min(...S.minima.map(m => S.f(m[0], m[1])));
      if (newField) field = null;
      st.t = newField ? st.N : Math.min(st.t, st.N);
      scrub.input.max = st.N; scrub.set(st.t, true);
      save(); draw(); board.innerHTML = boardHTML(); insp.refresh();
    }
    function save() {
      const o = { s: st.surf, n: st.N, view: st.view, on: [...st.on].join(','), x0: +st.start[0].toFixed(3), y0: +st.start[1].toFixed(3) };
      if (st.surf === 'bowl') { o.kappa = st.kappa; o.theta = st.theta; }
      if (st.surf === 'linreg') o.batch = st.batch; else if (st.noise) o.noise = st.noise;
      if (st.mu !== 0.9) o.mu = st.mu; if (st.b1 !== 0.9) o.b1 = st.b1; if (st.b2 !== 0.999) o.b2 = st.b2; if (st.rho !== 0.9) o.rho = st.rho;
      api.save(o);
    }
    const at = (k, t) => { const p = paths[k]; return p ? p[Math.min(t, p.length - 1)] : null; };
    const gap = f => Math.max(1e-12, f - fmin);
    function boardHTML() {
      const rows = [...st.on].map(k => {
        const p = paths[k], cur = at(k, st.t), hit = p.findIndex(q => gap(q.f) < 1e-3);
        const dmin = Math.min(...S.minima.map(m => Math.hypot(cur.x[0] - m[0], cur.x[1] - m[1])));
        const status = p.diverged && st.t >= p.diverged ? 'diverged' : hit >= 0 && hit <= st.t ? `within 10⁻³ at step ${hit}` : 'still going';
        return { k, f: cur.f, dmin, status };
      }).sort((a, b) => (isFinite(a.f) ? a.f : 1e300) - (isFinite(b.f) ? b.f : 1e300));
      return `<table><tr><th>Optimizer</th><th>Loss at step ${st.t}</th><th>Distance to a minimum</th><th>Status</th></tr>${rows.map(r => `<tr><td><i style="--c:var(--p-${COLOR[r.k]})"></i>${A.OPT[r.k].short}</td><td>${F(r.f, 4)}</td><td>${F(r.dmin, 3)}</td><td style="font-family:var(--ui)">${r.status}</td></tr>`).join('')}</table>`;
    }

    /* ---------- drawing: the contour map ---------- */
    const ramp = (t, C) => t < 0.5 ? PG.mix(PG.mix(C.surface, C.teal, 0.62), PG.mix(C.surface, C.gold, 0.55), t * 2) : PG.mix(PG.mix(C.surface, C.gold, 0.55), PG.mix(C.surface, C.rose, 0.62), (t - 0.5) * 2);
    // values on a grid over the box: log(f − f_min + c) scaled to [0, 1]
    function fieldGrid(W, H) {
      if (field && field.W === W && field.H === H && field.S === S) return field;
      const b = S.box, G = [], c = (S.key === 'linreg' ? 0.05 : S.key === 'bowl' ? 0.01 : 0.1);
      let lo = Infinity, hi = -Infinity;
      for (let j = 0; j < H; j++) { const row = []; for (let i = 0; i < W; i++) { const x = b.x0 + (b.x1 - b.x0) * i / (W - 1), y = b.y1 - (b.y1 - b.y0) * j / (H - 1); const v = Math.log(Math.max(0, S.f(x, y) - fmin) + c); row.push(v); if (v < lo) lo = v; if (v > hi) hi = v; } G.push(row); }
      field = { W, H, G, lo, hi, S, img: null };
      return field;
    }
    function draw() {
      if (!map.visible()) return;
      const C = PG.col();
      if (st.view === '3d') draw3d(C); else draw2d(C);
      drawChart(C);
      board.innerHTML = boardHTML();
    }
    function mapView(f) { return PG.view(S.box, f.w, f.h, { pad: 8, equal: true }); }
    function draw2d(C) {
      const f = map.fit(), ctx = f.ctx, v = mapView(f);
      ctx.fillStyle = C.surface; ctx.fillRect(0, 0, f.w, f.h);
      const W = 160, H = Math.round(160 * (S.box.y1 - S.box.y0) / (S.box.x1 - S.box.x0)) || 120, g = fieldGrid(W, H);
      if (!g.img || g.dark !== C.dark) {
        const off = document.createElement('canvas'); off.width = W; off.height = H;
        const oc = off.getContext('2d'), img = oc.createImageData(W, H), d = img.data;
        for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) { const c = PG.rgb(ramp((g.G[j][i] - g.lo) / (g.hi - g.lo || 1), C)), k = 4 * (j * W + i); d[k] = c[0]; d[k + 1] = c[1]; d[k + 2] = c[2]; d[k + 3] = 255; }
        oc.putImageData(img, 0, 0); g.img = off; g.dark = C.dark;
      }
      ctx.save(); ctx.imageSmoothingEnabled = true; ctx.drawImage(g.img, v.X(S.box.x0), v.Y(S.box.y1), v.X(S.box.x1) - v.X(S.box.x0), v.Y(S.box.y0) - v.Y(S.box.y1)); ctx.restore();
      // contour lines at evenly spaced log levels
      ctx.strokeStyle = PG.rgba(C.ink, 0.22); ctx.lineWidth = 1;
      const sx = (v.X(S.box.x1) - v.X(S.box.x0)) / (W - 1), sy = (v.Y(S.box.y0) - v.Y(S.box.y1)) / (H - 1), x0 = v.X(S.box.x0), y0 = v.Y(S.box.y1), lp = (u, w) => u / (u - w);
      ctx.beginPath();
      for (let L2 = 1; L2 < 16; L2++) {
        const lev = g.lo + (g.hi - g.lo) * L2 / 16;
        for (let j = 0; j < H - 1; j++) for (let i = 0; i < W - 1; i++) {
          const a = g.G[j][i] - lev, b = g.G[j][i + 1] - lev, c = g.G[j + 1][i + 1] - lev, d = g.G[j + 1][i] - lev, pts = [];
          if ((a > 0) !== (b > 0)) pts.push([i + lp(a, b), j]); if ((b > 0) !== (c > 0)) pts.push([i + 1, j + lp(b, c)]);
          if ((d > 0) !== (c > 0)) pts.push([i + lp(d, c), j + 1]); if ((a > 0) !== (d > 0)) pts.push([i, j + lp(a, d)]);
          for (let q = 0; q + 1 < pts.length; q += 2) { ctx.moveTo(x0 + pts[q][0] * sx, y0 + pts[q][1] * sy); ctx.lineTo(x0 + pts[q + 1][0] * sx, y0 + pts[q + 1][1] * sy); }
        }
      }
      ctx.stroke();
      // minima
      S.minima.forEach(m => { const px = v.X(m[0]), py = v.Y(m[1]); ctx.beginPath(); for (let i = 0; i < 10; i++) { const r = i % 2 ? 4 : 9, a = -Math.PI / 2 + i * Math.PI / 5; ctx.lineTo(px + r * Math.cos(a), py + r * Math.sin(a)); } ctx.closePath(); ctx.fillStyle = C.gold; ctx.fill(); ctx.strokeStyle = C.ink; ctx.lineWidth = 1.2; ctx.stroke(); });
      // paths
      const sel = insp.active();
      st.on.forEach(k => {
        const p = paths[k], col = C[COLOR[k]], n = Math.min(st.t, p.length - 1), clipX = x => M.clamp(x, -1e4, 1e4);
        ctx.beginPath(); for (let i = 0; i <= n; i++) { const px = clipX(v.X(p[i].x[0])), py = clipX(v.Y(p[i].x[1])); i ? ctx.lineTo(px, py) : ctx.moveTo(px, py); }
        ctx.strokeStyle = PG.rgba(C.surface, 0.8); ctx.lineWidth = 4.5; ctx.stroke(); ctx.strokeStyle = col; ctx.lineWidth = 2.2; ctx.stroke();
        if (n < 160) for (let i = 1; i <= n; i++) { ctx.beginPath(); ctx.arc(v.X(p[i].x[0]), v.Y(p[i].x[1]), 2.2, 0, 7); ctx.fillStyle = col; ctx.fill(); }
        const cur = p[n]; ctx.beginPath(); ctx.arc(v.X(cur.x[0]), v.Y(cur.x[1]), 6, 0, 7); ctx.fillStyle = col; ctx.fill(); ctx.strokeStyle = C.surface; ctx.lineWidth = 2; ctx.stroke();
      });
      // start marker
      const s0 = st.start, spx = v.X(s0[0]), spy = v.Y(s0[1]);
      ctx.beginPath(); ctx.arc(spx, spy, 8, 0, 7); ctx.fillStyle = C.surface; ctx.fill(); ctx.strokeStyle = C.ink; ctx.lineWidth = 2.2; ctx.stroke();
      ctx.beginPath(); ctx.arc(spx, spy, 3, 0, 7); ctx.fillStyle = C.ink; ctx.fill();
      PG.text(ctx, 'start', spx + 11, spy - 9, { C, size: 11.5, bold: true, halo: true });
      // the selected step: actual step vs the plain gradient step
      if (sel && sel.kind === 'step' && paths[sel.opt] && paths[sel.opt][sel.k]) {
        const q = paths[sel.opt][sel.k], prev = paths[sel.opt][sel.k - 1], col = C[COLOR[sel.opt]];
        const a = prev.x, lr = q.info.lr, gs = [a[0] - lr * q.info.g[0], a[1] - lr * q.info.g[1]];
        ctx.setLineDash([5, 4]); PG.arrow(ctx, v.X(a[0]), v.Y(a[1]), v.X(gs[0]), v.Y(gs[1]), { color: C.ink, lw: 1.8, head: 8 }); ctx.setLineDash([]);
        PG.arrow(ctx, v.X(a[0]), v.Y(a[1]), v.X(q.x[0]), v.Y(q.x[1]), { color: col, lw: 3.2, head: 10 });
        ctx.beginPath(); ctx.arc(v.X(a[0]), v.Y(a[1]), 9, 0, 7); ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.stroke();
      }
      if (sel && sel.kind === 'pt') {
        const x = sel.x, g = S.g(x[0], x[1]), gl = Math.hypot(g[0], g[1]) || 1, len = 0.09 * Math.min(S.box.x1 - S.box.x0, S.box.y1 - S.box.y0);
        PG.arrow(ctx, v.X(x[0]), v.Y(x[1]), v.X(x[0] - len * g[0] / gl), v.Y(x[1] - len * g[1] / gl), { color: C.ink, lw: 2.2, head: 8 });
        ctx.beginPath(); ctx.arc(v.X(x[0]), v.Y(x[1]), 4, 0, 7); ctx.fillStyle = C.ink; ctx.fill();
      }
      const axl = S.key === 'linreg' ? ['w', 'b'] : ['x', 'y'];
      PG.text(ctx, axl[0] + ' →', f.w - 12, f.h - 14, { C, size: 11, align: 'right', halo: true, color: C.ink2 });
      PG.text(ctx, '↑ ' + axl[1], 12, 16, { C, size: 11, halo: true, color: C.ink2 });
    }

    /* ---------- drawing: the 3-D surface ---------- */
    function proj3(f) {
      const s = Math.min(f.w, f.h) * 0.62, cx = f.w / 2, cy = f.h * 0.56, cy_ = Math.cos(st.yaw), sy_ = Math.sin(st.yaw), cp = Math.cos(st.pitch), sp = Math.sin(st.pitch);
      return (u, w, z) => { const x1 = u * cy_ - w * sy_, y1 = u * sy_ + w * cy_; return { X: cx + s * x1, Y: cy - s * (z * sp * 0.75 - y1 * cp), depth: y1 * sp + z * cp }; };
    }
    const toUW = (x, y) => [(x - S.box.x0) / (S.box.x1 - S.box.x0) - 0.5, (y - S.box.y0) / (S.box.y1 - S.box.y0) - 0.5];
    // 3-D height: log(f − f_min + c3) with a larger offset than the map's, so thin valleys stay smooth on a coarse mesh
    let zr = null;
    function zRange() { if (zr && zr.S === S) return zr; const c = (S.key === 'linreg' ? 0.05 : S.key === 'bowl' ? 0.01 : 0.1) * 10, b = S.box; let lo = Infinity, hi = -Infinity; for (let j = 0; j <= 80; j++) for (let i = 0; i <= 80; i++) { const v = Math.log(Math.max(0, S.f(b.x0 + (b.x1 - b.x0) * i / 80, b.y0 + (b.y1 - b.y0) * j / 80) - fmin) + c); lo = Math.min(lo, v); hi = Math.max(hi, v); } return (zr = { S, c, lo, hi }); }
    function zOf(x, y) { const r = zRange(), v = Math.log(Math.max(0, S.f(x, y) - fmin) + r.c); return 0.55 * M.clamp((v - r.lo) / (r.hi - r.lo || 1), 0, 1.05); }
    function draw3d(C) {
      const f = map.fit(), ctx = f.ctx, pr = proj3(f), g = null;
      ctx.fillStyle = C.surface; ctx.fillRect(0, 0, f.w, f.h);
      const n = 64, b = S.box, Z = [], Pt = [];
      for (let j = 0; j <= n; j++) { Z.push([]); Pt.push([]); for (let i = 0; i <= n; i++) { const x = b.x0 + (b.x1 - b.x0) * i / n, y = b.y0 + (b.y1 - b.y0) * j / n, z = zOf(x, y, g); Z[j].push(z); Pt[j].push(pr(i / n - 0.5, j / n - 0.5, z)); } }
      const quads = [];
      for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) { const a = Pt[j][i], bq = Pt[j][i + 1], c = Pt[j + 1][i + 1], d = Pt[j + 1][i]; quads.push({ a, b: bq, c, d, z: (Z[j][i] + Z[j][i + 1] + Z[j + 1][i + 1] + Z[j + 1][i]) / 4, depth: (a.depth + bq.depth + c.depth + d.depth) / 4, dzx: Z[j][i + 1] - Z[j][i], dzy: Z[j + 1][i] - Z[j][i] }); }
      quads.sort((p, q) => p.depth - q.depth);
      for (const q of quads) {
        const shade = M.clamp(0.82 + 9 * (q.dzx * Math.cos(st.yaw) + q.dzy * Math.sin(st.yaw)), 0.55, 1.15);
        const base = PG.rgb(ramp(M.clamp(q.z / 0.55, 0, 1), C)), col = `rgb(${base.map(v => Math.round(M.clamp(v * shade, 0, 255))).join(',')})`;
        ctx.beginPath(); ctx.moveTo(q.a.X, q.a.Y); ctx.lineTo(q.b.X, q.b.Y); ctx.lineTo(q.c.X, q.c.Y); ctx.lineTo(q.d.X, q.d.Y); ctx.closePath();
        ctx.fillStyle = col; ctx.fill(); ctx.strokeStyle = PG.rgba(C.ink, 0.08); ctx.lineWidth = 0.6; ctx.stroke();
      }
      st.on.forEach(k => {
        const p = paths[k], col = C[COLOR[k]], m = Math.min(st.t, p.length - 1);
        ctx.beginPath();
        for (let i = 0; i <= m; i++) { const [u, w] = toUW(p[i].x[0], p[i].x[1]); if (Math.abs(u) > 0.6 || Math.abs(w) > 0.6) break; const q = pr(u, w, zOf(p[i].x[0], p[i].x[1], g) + 0.012); i ? ctx.lineTo(q.X, q.Y) : ctx.moveTo(q.X, q.Y); }
        ctx.strokeStyle = PG.rgba(C.surface, 0.85); ctx.lineWidth = 4.5; ctx.stroke(); ctx.strokeStyle = col; ctx.lineWidth = 2.4; ctx.stroke();
        const cur = p[m], [u, w] = toUW(cur.x[0], cur.x[1]);
        if (Math.abs(u) <= 0.6 && Math.abs(w) <= 0.6) { const q = pr(u, w, zOf(cur.x[0], cur.x[1], g) + 0.012); ctx.beginPath(); ctx.arc(q.X, q.Y, 5.5, 0, 7); ctx.fillStyle = col; ctx.fill(); ctx.strokeStyle = C.surface; ctx.lineWidth = 1.6; ctx.stroke(); }
      });
      S.minima.forEach(mm => { const [u, w] = toUW(mm[0], mm[1]); const q = pr(u, w, zOf(mm[0], mm[1], g) + 0.01); ctx.beginPath(); ctx.arc(q.X, q.Y, 5, 0, 7); ctx.fillStyle = C.gold; ctx.fill(); ctx.strokeStyle = C.ink; ctx.lineWidth = 1.2; ctx.stroke(); });
      PG.text(ctx, 'Height: log of the loss above its minimum. Drag to rotate.', 10, f.h - 12, { C, size: 11, halo: true, color: C.ink2 });
    }

    /* ---------- the loss chart ---------- */
    let chartGeom = null;
    function drawChart(C) {
      if (!chart.visible()) return;
      const f = chart.fit(), ctx = f.ctx, pad = { l: 44, r: 10, t: 24, b: 24 };
      ctx.fillStyle = C.surface; ctx.fillRect(0, 0, f.w, f.h);
      let lo = Infinity, hi = -Infinity;
      st.on.forEach(k => paths[k].forEach(q => { if (isFinite(q.f)) { const v = Math.log10(gap(q.f)); lo = Math.min(lo, v); hi = Math.max(hi, v); } }));
      if (!isFinite(lo)) return;
      lo = Math.max(lo, hi - 14); if (hi - lo < 1) lo = hi - 1;
      const X = i => pad.l + (f.w - pad.l - pad.r) * i / st.N, Y = v => pad.t + (f.h - pad.t - pad.b) * (hi - v) / (hi - lo);
      chartGeom = { X, pad, w: f.w };
      ctx.strokeStyle = C.line; ctx.lineWidth = 1; ctx.font = `600 10px ${C.font}`; ctx.fillStyle = C.ink2; ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
      for (let e = Math.ceil(lo); e <= Math.floor(hi); e += Math.max(1, Math.ceil((hi - lo) / 6))) { ctx.beginPath(); ctx.moveTo(pad.l, Y(e)); ctx.lineTo(f.w - pad.r, Y(e)); ctx.stroke(); ctx.fillText('1e' + e, pad.l - 4, Y(e)); }
      ctx.textAlign = 'center'; ctx.fillText('step', (pad.l + f.w - pad.r) / 2, f.h - 8); ctx.fillText('0', X(0), f.h - 8); ctx.fillText(String(st.N), X(st.N), f.h - 8);
      st.on.forEach(k => { const p = paths[k]; ctx.beginPath(); p.forEach((q, i) => { if (!isFinite(q.f)) return; const yv = Y(M.clamp(Math.log10(gap(q.f)), lo, hi)); i ? ctx.lineTo(X(i), yv) : ctx.moveTo(X(i), yv); }); ctx.strokeStyle = C[COLOR[k]]; ctx.lineWidth = 2; ctx.stroke(); });
      ctx.strokeStyle = C.ink; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(X(st.t), pad.t); ctx.lineTo(X(st.t), f.h - pad.b); ctx.stroke(); ctx.setLineDash([]);
    }

    /* ---------- pointer ---------- */
    function nearestStep(px, py) {
      const f = map.fit(), v = mapView(f); let best = null, bd = 9;
      st.on.forEach(k => { const p = paths[k]; for (let i = 1; i <= Math.min(st.t, p.length - 1); i++) { const d = Math.hypot(v.X(p[i].x[0]) - px, v.Y(p[i].x[1]) - py); if (d < bd) { bd = d; best = { kind: 'step', opt: k, k: i, id: k + ':' + i }; } } });
      return best;
    }
    PG.pointer(map.el, {
      down: p => {
        if (st.view === '3d') { rot = { x: p.x, y: p.y, yaw: st.yaw, pitch: st.pitch }; return true; }
        const v = mapView(map.fit());
        if (Math.hypot(v.X(st.start[0]) - p.x, v.Y(st.start[1]) - p.y) < 12) { dragStart = true; return true; }
        if (p.e.shiftKey) { st.start = [v.ix(p.x), v.iy(p.y)]; rebuild(); return false; }
        return false;
      },
      drag: p => {
        if (rot) { st.yaw = rot.yaw + (p.x - rot.x) * 0.01; st.pitch = M.clamp(rot.pitch - (p.y - rot.y) * 0.008, 0.15, 1.5); draw(); return; }
        if (dragStart) { const v = mapView(map.fit()); st.start = [M.clamp(v.ix(p.x), S.box.x0, S.box.x1), M.clamp(v.iy(p.y), S.box.y0, S.box.y1)]; rebuild(); }
      },
      up: () => { rot = null; dragStart = false; },
      click: p => {
        if (st.view === '3d') return;
        const s = nearestStep(p.x, p.y), v = mapView(map.fit());
        insp.toggle(s || { kind: 'pt', id: v.ix(p.x).toFixed(3) + ',' + v.iy(p.y).toFixed(3), x: [v.ix(p.x), v.iy(p.y)] });
        draw();
      },
      hover: p => {
        if (st.view === '3d') return;
        const v = mapView(map.fit()), s = nearestStep(p.x, p.y), nearStart = Math.hypot(v.X(st.start[0]) - p.x, v.Y(st.start[1]) - p.y) < 12;
        map.el.style.cursor = nearStart ? 'grab' : s ? 'pointer' : 'crosshair';
        insp.hover(s || { kind: 'pt', id: v.ix(p.x).toFixed(2) + ',' + v.iy(p.y).toFixed(2), x: [v.ix(p.x), v.iy(p.y)] });
        if (!insp.pinned) draw();
      },
      leave: () => { insp.hover(null); if (!insp.pinned) draw(); }
    });
    PG.pointer(chart.el, { click: p => { if (!chartGeom) return; const t = Math.round((p.x - chartGeom.pad.l) / (chartGeom.w - chartGeom.pad.l - chartGeom.pad.r) * st.N); run.stop(); st.t = M.clamp(t, 0, st.N); scrub.set(st.t, true); draw(); insp.refresh(); } });
    map.el.addEventListener('keydown', e => {
      const s = insp.pinned;
      if (s && s.kind === 'step' && (e.key === 'ArrowRight' || e.key === 'ArrowLeft')) { e.preventDefault(); const k = M.clamp(s.k + (e.key === 'ArrowRight' ? 1 : -1), 1, paths[s.opt].length - 1); insp.pin({ kind: 'step', opt: s.opt, k, id: s.opt + ':' + k }); draw(); }
      else if (e.key === 'Enter' && st.on.size) { e.preventDefault(); const k0 = [...st.on][0]; insp.pin({ kind: 'step', opt: k0, k: 1, id: k0 + ':1' }); draw(); }
    });

    /* ---------- Inspector ---------- */
    const vecT = (v, d) => T.vec(v, d == null ? 3 : d);
    function explainStep(sel) {
      const p = paths[sel.opt]; if (!p || !p[sel.k]) return null;
      const q = p[sel.k], prev = p[sel.k - 1], I = q.info, k = sel.k, C = PG.col(), lr = I.lr, hp = I.hp;
      const tex = [], rows = [];
      const th0 = vecT(prev.x), g = vecT(I.g), d = vecT(I.d), th1 = vecT(q.x);
      if (sel.opt === 'gd') tex.push(`\\theta_{${k}}=${th0}-${T.n(lr, 4)}${g}=${th1}`);
      if (sel.opt === 'momentum' || sel.opt === 'nesterov') {
        tex.push(k === 1 ? `v_{1}=g_1=${vecT(I.v)}` : `v_{${k}}=${T.n(hp.mu, 2)}${vecT(I.vPrev)}+${g}=${vecT(I.v)}`);
        tex.push(sel.opt === 'momentum' ? `\\theta_{${k}}=\\theta_{${k - 1}}-${T.n(lr, 4)}\\,v_{${k}}=${th1}` : `\\theta_{${k}}=\\theta_{${k - 1}}-${T.n(lr, 4)}\\,(g_{${k}}+${T.n(hp.mu, 2)}v_{${k}})=${th1}`);
      }
      if (sel.opt === 'adagrad') { tex.push(`s_{${k}}=s_{${k - 1}}+g_{${k}}^2=${vecT(I.s, 4)}`); tex.push(`\\Delta\\theta_i=-\\frac{${T.n(lr, 4)}\\,g_i}{\\sqrt{s_i}+\\epsilon}:\\ ${d}`); }
      if (sel.opt === 'rmsprop') { tex.push(`s_{${k}}=${T.n(hp.rho, 3)}\\,s_{${k - 1}}+${T.n(1 - hp.rho, 3)}\\,g_{${k}}^2=${vecT(I.s, 4)}`); tex.push(`\\Delta\\theta_i=-\\frac{${T.n(lr, 4)}\\,g_i}{\\sqrt{s_i}+\\epsilon}:\\ ${d}`); }
      if (sel.opt === 'adam') {
        tex.push(`m_{${k}}=${vecT(I.m, 4)},\\quad v_{${k}}=${vecT(I.v, 5)}`);
        tex.push(`\\hat m=\\frac{m}{1-${T.n(hp.b1, 3)}^{${k}}}=${vecT(I.mh, 4)},\\quad \\hat v=\\frac{v}{1-${T.n(hp.b2, 4)}^{${k}}}=${vecT(I.vh, 4)}`);
        tex.push(`\\Delta\\theta=-${T.n(lr, 4)}\\frac{\\hat m}{\\sqrt{\\hat v}+\\epsilon}=${d}`);
      }
      if (sel.opt === 'newton') {
        tex.push(`H=${T.mat(I.H, 2)},\\quad \\text{eigenvalues } ${T.n(I.eig[0], 2)},\\ ${T.n(I.eig[1], 2)}`);
        tex.push(`\\lambda=${T.n(I.lam, 3)},\\quad \\Delta\\theta=-${T.n(lr, 2)}(H+\\lambda I)^{-1}g=${d}`);
      }
      const ratio = [0, 1].map(i => Math.abs(I.g[i]) > 1e-12 ? -I.d[i] / I.g[i] : NaN);
      rows.push(['loss before → after', `${F(prev.f, 5)} → ${F(q.f, 5)}`]);
      rows.push(['gradient g', `(${F(I.g[0], 3)}, ${F(I.g[1], 3)})`]);
      rows.push(['step Δθ', `(${F(I.d[0], 4)}, ${F(I.d[1], 4)})`]);
      rows.push(['step length', F(Math.hypot(I.d[0], I.d[1]), 4)]);
      rows.push(['effective rate per coordinate −Δθᵢ/gᵢ', `${F(ratio[0], 4)}, ${F(ratio[1], 4)}`]);
      if (I.batch) rows.push(['minibatch (point indices)', I.batch.join(', ')]);
      const body = `<p>${WHY[sel.opt]}</p><p>The dashed arrow is what plain gradient descent with this η would do; the colored arrow is the step this optimizer actually took.</p>` + (I.batch ? '<p>This step used the gradient of a random minibatch, not the full loss: that is why the path wobbles.</p>' : '') + (S.stochastic ? '' : st.noise ? '<p>Gradient noise is on: each gradient has Gaussian noise added.</p>' : '');
      return { kicker: `${A.OPT[sel.opt].name} · step ${k} of ${p.length - 1}`, color: C[COLOR[sel.opt]], title: `How step ${k} was computed`, body, tex, rows, foot: 'Left and right arrow keys step through this path while the map has focus.' };
    }
    function explainPoint(sel) {
      const x = sel.x, f = S.f(x[0], x[1]), g = S.g(x[0], x[1]), H = S.h(x[0], x[1]), ev = M.eigSym(H).values;
      const kind = ev[1] > 0 ? 'curves up in every direction (locally a bowl)' : ev[0] < 0 ? 'curves down in every direction (locally a hill)' : 'curves up one way and down the other (locally a saddle)';
      const cond = ev[1] > 0 ? ev[0] / ev[1] : NaN;
      const nm = S.key === 'linreg' ? ['w', 'b'] : ['x', 'y'];
      return { kicker: `The point (${nm[0]}, ${nm[1]}) = (${F(x[0], 3)}, ${F(x[1], 3)})`, title: 'Slope and curvature here',
        body: `<p>The arrow points downhill, along −∇f. Here the surface ${kind}.${isFinite(cond) ? ` The curvatures differ by a factor of ${F(cond, 3)} (the local condition number): the larger it is, the more gradient descent zig-zags.` : ''}</p>`,
        tex: [`f=${T.n(f, 4)},\\quad \\nabla f=${T.vec(g, 3)}`, `H=\\nabla^2 f=${T.mat(H, 2)},\\quad \\lambda_{1,2}=${T.n(ev[0], 3)},\\ ${T.n(ev[1], 3)}`],
        rows: [['|∇f|', F(Math.hypot(g[0], g[1]), 4)], ['largest stable GD rate 2/λ_max', ev[0] > 0 ? F(2 / ev[0], 4) : '–']] };
    }
    const insp = PG.inspector(L.insp, {
      same: (a, b) => a && b && a.kind === b.kind && a.id === b.id,
      idle: () => ({ kicker: S.name, title: 'The race', body: `<p>${S.note}</p><p>All optimizers start at the same point with their own learning rate η. Click any dot on a path to see how that step was computed; hover the map to read the slope and curvature there.</p>`, tex: [...st.on].flatMap(k => RULE[k]) }),
      explain: sel => (sel.kind === 'step' ? explainStep(sel) : explainPoint(sel)),
      onPin: () => draw()
    });

    /* ---------- start ---------- */
    buildSurfaceControls();
    if (P.lrs) P.lrs.split(',').forEach(t => { const [k, v] = t.split(':'); if (KEYS.includes(k) && +v > 0) st.lr[k] = +v; });
    rebuild(true);
    const offR = PG.onResize(L.stage, () => draw()), offT = PG.onTheme(() => { field = field && Object.assign(field, { img: null }); draw(); });
    api.about(`<h2>How to use this lab</h2>
<ul><li><b>Pick a surface</b> and the optimizers to race. Each has its own learning rate η (the slider under its name; the default is a sensible value for that surface).</li>
<li><b>Move the start</b> by dragging the white start marker, or Shift-click anywhere on the map. All paths recompute at once.</li>
<li><b>Replay and scrub.</b> Play animates the race from step 0; the "Show up to step" slider, or a click on the loss chart, jumps to any step.</li>
<li><b>Inspect.</b> Click a dot on a path to pin that step: the Inspector shows the update with every number, and the map draws the actual step (colored arrow) next to what plain gradient descent would have done (dashed arrow). Hover the map for the gradient and the curvature (Hessian eigenvalues) at any point.</li>
<li><b>3-D view.</b> Switch the view to see the same surface in perspective; drag to rotate.</li></ul>
<h2>Things to try</h2>
<ul><li>Narrow valley, κ = 10, then κ = 100: why does gradient descent zig-zag, and which optimizer is least affected? Read the "largest stable rate 2/λ_max" on hover.</li>
<li>Raise gradient descent's η a little at a time on the narrow valley until it diverges. Compare with 2/λ_max.</li>
<li>Rosenbrock with 1000 steps: everyone finds the valley quickly; who gets to (1, 1)? Pin late Adam steps and compare m̂ and v̂.</li>
<li>Himmelblau: drag the start around the middle. Which of the four minima does each optimizer pick, and why does momentum sometimes go to a different one?</li>
<li>Saddle point with the start almost on the ridge: compare gradient descent with and without gradient noise.</li>
<li>Linear regression loss: batch size 40 (full gradient) against batch size 1. Pin steps of the batch-1 path and see the random minibatch each step used.</li>
<li>Rastrigin: every method stops in a local minimum. Move the start and see how the answer changes.</li></ul>
<p>The update rules follow the PyTorch documentation, and the paths are checked against an independent NumPy implementation.</p>`);
    return { destroy() { run.destroy(); offR(); offT(); insp.destroy(); } };
  });
})();
