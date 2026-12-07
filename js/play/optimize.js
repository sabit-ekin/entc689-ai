/* Optimizer arena (#play-optimize): seven optimizers race on famous loss surfaces, on a contour map or a
   rotatable 3-D surface, with a loss chart and a leaderboard. Click any step to see its update with the numbers;
   hover the map to read the gradient and curvature there. Paths come from optimize-algo.js (tested in node).
   Modes (tab bar, link parameter mx): Classic (the race), Inside the update (one update as a block diagram with its
   numbers, and the parts that add up to the step), Step by step (the same update box by box), Guess the winner. */
(function () {
  'use strict';
  const M = window.PGM, A = window.PGA.optimize, T = PG.tex, F = PG.fmt, esc = PG.esc;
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
  // the modes: [key, tab label, one-line description shown at the top of the panel (and as the tab's tooltip)]
  const MODES = [
    ['classic', 'Classic', 'The race: every path on the map, the loss chart and the leaderboard.'],
    ['inside', 'Inside the update', 'One update of one optimizer as a block diagram with its real numbers. Every optimizer builds a direction u and a rate r, then steps Δθ = −r ⊙ u. Pick the optimizer and the update (or click a dot on a path); click any box or bar for its math.'],
    ['story', 'Step by step', 'Press Replay and one update unfolds box by box, in the diagram and on the map, with the Inspector narrating each box. Then the next update follows.'],
    ['guess', 'Guess the winner', 'The race is hidden. Guess which optimizer wins, then watch the race. The winner is the first to get within 10⁻³ of the lowest loss; if nobody does, the lowest loss at the end.']
  ];
  // the boxes of one update, in the order Step by step lights them. Top lane: the direction u; bottom lane: the rate r
  const SEQ = { gd: ['th0', 'g', 'r2', 'step', 'th1'], momentum: ['th0', 'g', 'u1', 'r2', 'step', 'th1'], nesterov: ['th0', 'g', 'u1', 'u2', 'r2', 'step', 'th1'], adagrad: ['th0', 'g', 'r1', 'r2', 'step', 'th1'], rmsprop: ['th0', 'g', 'r1', 'r2', 'step', 'th1'], adam: ['th0', 'g', 'u1', 'u2', 'r1', 'r2', 'step', 'th1'], newton: ['th0', 'g', 'r1', 'r2', 'u2', 'step', 'th1'] };
  const PREF = ['adam', 'momentum', 'nesterov', 'rmsprop', 'adagrad', 'newton', 'gd'];
  const TITLE = {
    th0: () => 'θ before', g: () => 'gradient g', step: () => 'step Δθ', th1: () => 'θ after',
    u1: k => (k === 'adam' ? 'mean m' : 'velocity v'),
    u2: k => (k === 'adam' ? 'corrected m̂' : k === 'nesterov' ? 'look-ahead' : 'direction u'),
    r1: k => (k === 'adam' ? 'mean square v' : k === 'newton' ? 'Hessian H' : k === 'adagrad' ? 'sum of g²' : 'average of g²'),
    r2: k => (k === 'newton' ? 'damped H + λI' : k === 'adam' ? 'rate η/√v̂' : k === 'adagrad' || k === 'rmsprop' ? 'rate η/√s' : 'rate η')
  };
  // the "adds up" view: the weight of past gradient j in update k, and the part it contributes (for the Inspector)
  const WF = { gd: 'w=1', momentum: 'w=\\mu^{k-j}', nesterov: 'w=1+\\mu\\ (j=k),\\quad w=\\mu^{k-j+1}\\ (j<k)', adam: 'w=\\frac{(1-\\beta_1)\\,\\beta_1^{k-j}}{1-\\beta_1^{k}}', adagrad: 'w=1', rmsprop: 'w=(1-\\rho)\\,\\rho^{k-j}' };
  const PF = { gd: '-\\eta\\,w\\,g_j', momentum: '-\\eta\\,w\\,g_j', nesterov: '-\\eta\\,w\\,g_j', adam: '-r\\odot w\\,g_j', adagrad: 'w\\,g_j^2', rmsprop: 'w\\,g_j^2' };

  PG.register('optimize', function (body, api) {
    const P = api.params;
    const st = {
      surf: A.SURF[P.s] ? P.s : 'bowl', kappa: +P.kappa || 10, theta: P.theta != null ? +P.theta : 0.5,
      N: +P.n || 150, t: 0, view: P.view === '3d' ? '3d' : '2d', noise: +P.noise || 0, batch: +P.batch || 8,
      on: new Set((P.on || 'gd,momentum,rmsprop,adam').split(',').filter(k => KEYS.includes(k))),
      lr: {}, mu: P.mu != null ? +P.mu : 0.9, b1: P.b1 != null ? +P.b1 : 0.9, b2: P.b2 != null ? +P.b2 : 0.999, rho: P.rho != null ? +P.rho : 0.9,
      start: P.x0 != null && P.y0 != null ? [+P.x0, +P.y0] : null, yaw: -0.7, pitch: 0.95,
      // the mode, the optimizer looked inside (io), the box reached in Step by step (rev), the guess and the score
      mx: MODES.some(m => m[0] === P.mx) ? P.mx : 'classic', io: KEYS.includes(P.io) ? P.io : null, rev: -1, guess: null, score: [0, 0]
    };
    let S = A.surface(st.surf, { kappa: st.kappa, theta: st.theta }), paths = {}, fmin = 0, field = null, dragStart = false, rot = null;
    let gen = 0, anMemo = null, panelSig = '', storyT = 0;   // gen: bumped whenever the paths are recomputed

    /* ---------- layout ---------- */
    const L = PG.layout(body);
    const grow = PG.grow(body, { stick: st.mx === 'classic' });   // no scrolling inside: in a mode the lab grows with the panel
    L.stage.classList.add('op-stage');
    if (!document.getElementById('op-style')) {
      const s = document.createElement('style'); s.id = 'op-style';
      s.textContent = '.pg-stage.op-stage{display:grid;grid-template-columns:minmax(0,1fr);grid-template-rows:minmax(0,1fr);gap:.6em}.op-left{display:grid;grid-template-columns:minmax(0,1fr);grid-template-rows:minmax(0,1fr) 12.5em;gap:.6em;min-height:0;min-width:0}.op-side{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.15fr);gap:.6em;min-height:0}.op-board{font:400 .78em var(--ui);background:var(--surface);border:1px solid var(--line);border-radius:8px;padding:.4em .6em;overflow:hidden;container-type:inline-size}.op-dm2{display:none}@container (max-width:420px){.op-board .op-dm{display:none}.op-board .op-dm2{display:block;font-size:.86em;font-weight:400;color:var(--ink-2)}}.op-board table{width:100%;border-collapse:collapse}.op-board th{font-weight:700;color:var(--ink-2);text-align:left;padding:.15em .3em;vertical-align:bottom;white-space:nowrap}.op-board td{padding:.15em .3em;font-family:var(--mono);font-size:.95em;white-space:nowrap}.op-board tr+tr td{border-top:1px solid var(--line)}.op-board i,.op-rank i,.op-who i{display:inline-block;width:.75em;height:.75em;border-radius:50%;background:var(--c);margin-right:.35em;vertical-align:-.05em}.op-opt .ctl{padding-left:1.6em}.op-sw{display:inline-block;width:.8em;height:.8em;border-radius:50%;background:var(--c)}'
        + '.op-panel{display:none;align-self:start}.pg-stage.op-stage.op-mix{grid-template-rows:auto;align-content:start}.op-mix .op-left{grid-template-rows:22em 8.5em}.op-mix .op-side{grid-template-columns:minmax(0,1fr)}.op-mix .op-board{display:none}.op-mix .op-panel{display:block}'
        + '.pg-stage.op-stage.op-mix.op-wide{grid-template-columns:minmax(0,1fr) minmax(0,1.15fr)}.op-mix.op-wide .op-left{position:sticky;top:var(--pg-top);align-self:start;height:min(calc(100vh - 54px - 1.6em),40em);grid-template-rows:minmax(0,1fr) 8.5em}'
        + '.op-hint{color:var(--ink-2);margin:0 0 .5em;line-height:1.45}.op-who{display:flex;flex-wrap:wrap;gap:.3em;margin:.1em 0 .45em}.op-who .btn{font-size:.85em;padding:.25em .7em}.op-who .btn[aria-pressed="true"]{border-color:var(--c);box-shadow:inset 0 0 0 1px var(--c);background:color-mix(in srgb,var(--c) 14%,var(--surface))}'
        + '.op-bar{display:flex;gap:.4em;align-items:center;flex-wrap:wrap;margin:.1em 0 .5em;font-size:.9em;color:var(--ink-2)}.op-wf .pg-n rect{fill:color-mix(in srgb,var(--c) 42%,var(--surface))}.op-wf .pg-n.on rect{fill:color-mix(in srgb,var(--c) 72%,var(--surface))}.op-wrow{cursor:pointer}.op-dim{opacity:.22}'
        + '.op-gbox{min-height:20em}.op-gbox .pg-verdict{min-height:4.6em}.op-rank{width:100%;border-collapse:collapse;font-size:.92em}.op-rank th{text-align:left;color:var(--ink-2);font-weight:700;padding:.2em .35em;vertical-align:bottom}.op-rank td{padding:.2em .35em;border-top:1px solid var(--line);white-space:nowrap}.op-rank td.n{font-family:var(--mono)}.op-empty{color:var(--ink-2);padding:2em 1em;text-align:center}'
        + '@media (max-width:760px){.pg-stage.op-stage,.pg-stage.op-stage.op-mix{grid-template-rows:auto}.op-left,.op-mix .op-left{grid-template-rows:auto auto}.pg-stage.op-stage .op-map{min-height:72vw}.op-side{grid-template-columns:1fr}.op-side .pg-cv{min-height:50vw}.op-gbox{min-height:27em}}';
      document.head.appendChild(s);
    }
    const left = PG.el(L.stage, 'div', 'op-left');
    const map = PG.canvas(left, { label: 'Loss surface with the optimizer paths', drag: true, cls: 'op-map' });
    const side = PG.el(left, 'div', 'op-side');
    const chart = PG.canvas(side, { label: 'Loss against step for each optimizer', caption: 'Loss above the minimum, log scale' });
    const board = PG.el(side, 'div', 'op-board');
    // the panel of a mode: block diagram, the parts that add up, the replay buttons or the guess
    const panel = PG.dpanel(L.stage, { onBox: id => boxClick(id), onHover: id => insp.hover(id ? { kind: 'box', id } : null) });
    panel.classList.add('op-panel'); panel.removeAttribute('aria-live');   // the Inspector narrates; the panel redraws while playing
    const modeBar = PG.modes(body, MODES, st.mx, v => setMode(v));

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

    const gR = PG.ui.group(L.rail, 'Run', { run: true });
    const run = PG.runner(gR, {
      speeds: [['Slow', 0.25], ['Normal', 1], ['Fast', 4]], speed: 1,
      step: () => { if (st.t >= st.N) st.t = 0; st.t++; scrub.set(st.t, true); return st.t < st.N; },   // Play at the end replays from step 0
      reset: () => { st.t = 0; scrub.set(0, true); },
      toEnd: () => { st.t = st.N; scrub.set(st.N, true); },
      draw: () => { draw(); insp.refresh(); },
      visible: () => map.visible()
    });
    const scrub = PG.ui.slider(gR, { label: 'Show up to step', min: 0, max: st.N, step: 1, value: st.N, onInput: v => { run.stop(); stopStory(); st.rev = -1; st.t = v; draw(); insp.refresh(); } });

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
    const focus = () => st.mx === 'inside' || st.mx === 'story';
    const hidden = () => st.mx === 'guess' && st.guess == null;   // the race is not shown before the guess
    function rebuild(newField) {
      if (!S) S = A.surface(st.surf, { kappa: st.kappa, theta: st.theta });
      if (!st.start) st.start = S.start.slice();
      const hp = { mu: st.mu, b1: st.b1, b2: st.b2, rho: st.rho, eps: 1e-8, damp: 1e-3 };
      paths = {};
      st.on.forEach(k => { paths[k] = A.run(S, k, st.start, st.N, { lr: st.lr[k] || S.lrs[k], hp, noise: S.stochastic ? 0 : st.noise * NOISE[st.surf], batch: S.stochastic ? st.batch : 0, seed: 7 }); });
      fmin = Math.min(...S.minima.map(m => S.f(m[0], m[1])));
      gen++; anMemo = null; stopStory(); st.rev = -1;
      if (st.mx === 'guess' && st.guess != null) { st.guess = null; run.stop(); }   // a new race: guess again
      syncIO();
      if (newField) field = null;
      st.t = newField ? (focus() ? Math.min(st.N, 8) : st.N) : Math.min(st.t, st.N);
      scrub.input.max = st.N; scrub.set(st.t, true);
      layoutMode(); save(); draw(); board.innerHTML = st.mx === 'classic' ? boardHTML() : ''; insp.refresh();
    }
    function save() {
      const o = { s: st.surf, n: st.N, view: st.view, on: [...st.on].join(','), x0: +st.start[0].toFixed(3), y0: +st.start[1].toFixed(3) };
      if (st.surf === 'bowl') { o.kappa = st.kappa; o.theta = st.theta; }
      if (st.surf === 'linreg') o.batch = st.batch; else if (st.noise) o.noise = st.noise;
      if (st.mu !== 0.9) o.mu = st.mu; if (st.b1 !== 0.9) o.b1 = st.b1; if (st.b2 !== 0.999) o.b2 = st.b2; if (st.rho !== 0.9) o.rho = st.rho;
      if (st.mx !== 'classic') o.mx = st.mx;
      if (focus() && st.io) o.io = st.io;
      api.save(o);
    }
    const at = (k, t) => { const p = paths[k]; return p ? p[Math.min(t, p.length - 1)] : null; };
    const gap = f => Math.max(1e-12, f - fmin);
    const axes = () => (S.key === 'linreg' ? ['w', 'b'] : ['x', 'y']);
    function boardHTML() {
      const rows = A.rank(paths, fmin, st.t, { by: 'loss' }).rows.map(r => {
        const cur = at(r.k, st.t), dmin = Math.min(...S.minima.map(m => Math.hypot(cur.x[0] - m[0], cur.x[1] - m[1])));
        return { k: r.k, f: r.f, dmin, status: r.div ? 'diverged' : r.hit >= 0 ? `within 10⁻³ at step ${r.hit}` : 'still going' };
      });
      // one line per optimizer, so seven fit without scrolling; a narrow board puts the distance under the loss
      return `<table><tr><th>Optimizer</th><th>Loss at step ${st.t}<span class="op-dm2">distance to min.</span></th><th class="op-dm">Distance to min.</th><th>Status</th></tr>${rows.map(r => `<tr><td><i style="--c:var(--p-${COLOR[r.k]})"></i>${A.OPT[r.k].short}</td><td>${F(r.f, 4)}<span class="op-dm2">${F(r.dmin, 3)}</span></td><td class="op-dm">${F(r.dmin, 3)}</td><td style="font-family:var(--ui)">${r.status}</td></tr>`).join('')}</table>`;
    }

    /* ---------- the modes ---------- */
    function setMode(v) {
      stopStory(); run.stop();
      st.mx = v; st.rev = -1; st.guess = null; panelSig = '';
      modeBar.set(v); grow.stick(v === 'classic');
      if (focus() && (st.t < 1 || st.t >= st.N)) st.t = Math.min(st.N, 8);   // at the end every number is near zero
      scrub.set(st.t, true);
      layoutMode(); insp.hover(null); insp.pin(null);
      save(); draw(); board.innerHTML = st.mx === 'classic' ? boardHTML() : ''; insp.refresh();
    }
    function layoutMode() {
      const mix = st.mx !== 'classic';
      L.stage.classList.toggle('op-mix', mix);
      L.stage.classList.toggle('op-wide', mix && L.stage.clientWidth > 1100);   // a wide stage puts the panel beside the map
      run.el.style.display = st.mx === 'story' ? 'none' : '';                    // Step by step has its own Play
      gR.style.visibility = hidden() ? 'hidden' : '';                            // no scrubbing before the guess; keeps its space
    }
    // the optimizer looked inside: kept while it is switched on
    function syncIO() {
      const was = st.io;
      if (!st.io || !st.on.has(st.io)) st.io = PREF.find(k => st.on.has(k)) || null;
      if (was !== st.io && insp) insp.pin(null);
    }
    const curK = () => { const p = st.io && paths[st.io]; return p && p.length > 1 ? M.clamp(st.t, 1, p.length - 1) : 0; };
    function anat() {
      const k = curK(); if (!k) return null;
      if (anMemo && anMemo.gen === gen && anMemo.io === st.io && anMemo.k === k) return anMemo.a;
      const a = A.anatomy(st.io, paths[st.io], k); anMemo = { gen, io: st.io, k, a }; return a;
    }
    // the last step drawn on the map: in Step by step, update k shows up only when its last box is lit
    const shownT = () => { if (st.mx !== 'story' || !st.io) return st.t; const k = curK(); return k && st.rev < SEQ[st.io].length - 1 ? k - 1 : Math.max(st.t, k); };
    function stopStory() { clearInterval(storyT); storyT = 0; }
    function pickIO(k) { if (!st.on.has(k)) return; st.io = k; stopStory(); st.rev = -1; insp.pin(null); save(); draw(); insp.refresh(); }
    function stepK(d) {
      const p = st.io && paths[st.io]; if (!p || p.length < 2) return;
      stopStory(); run.stop(); st.rev = -1; st.t = M.clamp(curK() + d, 1, p.length - 1); scrub.set(st.t, true); draw(); insp.refresh();
    }
    function story(act) {
      const p = st.io && paths[st.io]; if (!p || p.length < 2) return;
      const s = SEQ[st.io], last = s.length - 1, n = p.length - 1;
      const show = () => { scrub.set(st.t, true); if (st.rev >= 0) insp.pin({ kind: 'box', id: s[st.rev] }); else insp.pin(null); draw(); insp.refresh(); };
      const fwd = () => { if (st.rev < last) { st.rev++; return true; } if (curK() < n) { st.t = curK() + 1; st.rev = 0; return true; } return false; };
      if (act === 'play') {
        if (storyT) { stopStory(); draw(); return; }
        if (curK() >= n && st.rev >= last) st.rev = -1;   // Replay the last update
        if (PG.reduced()) { st.rev = last; show(); return; }
        storyT = setInterval(() => { if (!map.visible()) { stopStory(); return; } if (!fwd() || (curK() >= n && st.rev >= last)) stopStory(); show(); }, 900);
        fwd(); show(); return;
      }
      stopStory();
      if (act === 'reset') st.rev = -1;
      if (act === 'fwd') fwd();
      if (act === 'back') { if (st.rev > -1) st.rev--; else if (curK() > 1) { st.t = curK() - 1; st.rev = last; } }
      show();
    }
    function boxClick(id) {
      if (!focus() || !anat()) return;
      if (st.mx === 'story') { stopStory(); const i = SEQ[st.io].indexOf(id); if (i >= 0) { st.rev = i; insp.pin({ kind: 'box', id }); draw(); insp.refresh(); return; } }
      insp.toggle({ kind: 'box', id }); draw();
    }
    function makeGuess(k) {
      if (st.guess != null || !paths[k]) return;
      const R = A.rank(paths, fmin, st.N, { by: 'race' });
      st.guess = k; st.score[1]++; if (R.winners.includes(k)) st.score[0]++;
      layoutMode(); insp.pin(null);
      st.t = 0; scrub.set(0, true); draw(); insp.refresh();
      run.play();   // watch the race (reduced motion: jump to the end)
    }
    // the rail's Play redraws the panel every frame: stop it on press, so the click lands on the box that was pressed
    panel.addEventListener('pointerdown', () => { if (run.playing()) run.stop(); });
    panel.addEventListener('click', e => {
      const b = e.target.closest('[data-act],[data-io],[data-guess]'); if (!b || !panel.contains(b)) return;
      if (b.dataset.guess) { makeGuess(b.dataset.guess); return; }
      if (b.dataset.io) { pickIO(b.dataset.io); return; }
      const act = b.dataset.act;
      if (act === 'kprev' || act === 'knext') stepK(act === 'knext' ? 1 : -1); else story(act);
    });

    /* ---------- the panel ---------- */
    const BX = [2, 110, 218, 326, 434, 542], BW = 96, BH = 54, YT = 44, YM = 86, YB = 128, DH = 240;
    function lines(id, a, nm) {
      const two = v => [`${nm[0]}  ${F(v[0], 3)}`, `${nm[1]}  ${F(v[1], 3)}`];
      if (id === 'th0') return two(a.th0);
      if (id === 'th1') return two(a.th1);
      if (id === 'g') return two(a.g);
      if (id === 'step') return two(a.d);
      if (id === 'u1') return two(a.key === 'adam' ? a.m : a.v);
      if (id === 'u2') return two(a.u);
      if (id === 'r1') return a.key === 'newton' ? [`λ₁  ${F(a.eig[0], 3)}`, `λ₂  ${F(a.eig[1], 3)}`] : two(a.key === 'adam' ? a.v : a.s);
      if (id === 'r2') return a.key === 'newton' ? [`λ  ${F(a.lam, 3)}`, `min eig. ${F(a.minEig, 3)}`] : a.key === 'adam' || a.key === 'adagrad' || a.key === 'rmsprop' ? two(a.r) : [`η  ${F(a.lr, 4)}`, 'every coordinate'];
      return ['', ''];
    }
    // the update as two lanes, direction u on top and rate r below, that meet at the step: same layout for every optimizer
    function diagramSVG(a, o) {
      const D = PG.dg({}), key = a.key, has = new Set(SEQ[key]), nm = axes();
      const cls = id => (o.sel === id ? ' on' : '') + (o.cur === id ? ' cur' : '') + (o.dim && o.dim.has(id) ? ' dim' : '');
      const node = (id, x, y, c) => { const [l1, l2] = lines(id, a, nm), cx = x + BW / 2; return `<g class="pg-n pg-c-${c}${cls(id)}" data-id="${id}"><rect x="${x}" y="${y}" width="${BW}" height="${BH}" rx="6"/><text x="${cx}" y="${y + 17}" text-anchor="middle">${esc(TITLE[id](key))}</text><text class="s" x="${cx}" y="${y + 33}" text-anchor="middle">${esc(l1)}</text><text class="s" x="${cx}" y="${y + 47}" text-anchor="middle">${esc(l2)}</text></g>`; };
      const R = i => BX[i] + BW, Lx = i => BX[i], yt = YT + BH / 2, ym = YM + BH / 2, yb = YB + BH / 2;
      let h = D.lab(BX[0] + BW / 2, 16, 'before', 'h') + D.lab(BX[1] + BW / 2, 16, 'gradient', 'h') + D.lab((BX[2] + BX[3] + BW) / 2, 16, 'direction and rate', 'h') + D.lab(BX[4] + BW / 2, 16, 'step', 'h') + D.lab(BX[5] + BW / 2, 16, 'after', 'h');
      h += D.lab(BX[2], YT - 6, 'direction u', 's', 'start') + D.lab(BX[2], YB + BH + 14, key === 'newton' ? 'curvature' : 'rate r', 's', 'start');
      h += D.edge(R(0), ym, Lx(1), ym);
      if (has.has('u1')) h += D.edge(R(1), ym, Lx(2), yt) + (has.has('u2') ? D.edge(R(2), yt, Lx(3), yt) + D.edge(R(3), yt, Lx(4), ym) : D.edge(R(2), yt, Lx(4), ym));
      else if (has.has('u2')) h += D.edge(R(1), ym, Lx(3), yt) + D.edge(R(3), yt, Lx(4), ym);   // Newton: g goes into the solve
      else h += D.edge(R(1), ym, Lx(4), ym);                                                      // the direction is g itself
      if (has.has('r1')) h += D.edge(R(1), ym, Lx(2), yb) + D.edge(R(2), yb, Lx(3), yb);
      if (key === 'newton') h += `<path class="pg-e" d="M${BX[3] + BW / 2} ${YB} V${YT + BH}"/>`;   // H + λI goes into the solve
      else h += D.edge(R(3), yb, Lx(4), ym);
      h += D.edge(R(4), ym, Lx(5), ym);
      const xa = BX[0] + BW / 2, xb = BX[5] + BW / 2, yl = 214;
      h += `<path class="pg-e" d="M${xa} ${YM + BH} V${yl - 8} Q${xa} ${yl} ${xa + 8} ${yl} H${xb - 8} Q${xb} ${yl} ${xb} ${yl - 8} V${YM + BH}"/>` + D.lab(320, yl + 16, 'θ after = θ before + Δθ', 's');
      const col = COLOR[key];
      h += node('th0', BX[0], YM, 'slate') + node('g', BX[1], YM, 'teal');
      if (has.has('u1')) h += node('u1', BX[2], YT, 'purple');
      if (has.has('u2')) h += node('u2', BX[3], YT, 'purple');
      if (has.has('r1')) h += node('r1', BX[2], YB, 'orange');
      if (has.has('r2')) h += node('r2', BX[3], YB, 'orange');
      h += node('step', BX[4], YM, col) + node('th1', BX[5], YM, 'slate');
      return D.svg(DH, h, `Block diagram of update ${a.k} of ${A.OPT[key].name}`);
    }
    // the parts of the step (or of the scale s): the five most recent gradients, the older ones together, the total
    // (grouped by A.partRows, tested); here only the labels
    function wrows(a) {
      return a.rows.map(r => Object.assign({}, r, {
        total: r.kind === 'total',
        label: r.kind === 'eigen' ? `curvature dir. ${r.j0 + 1}` : r.kind === 'term' ? `step ${r.j0}${r.j0 === a.k ? ' (now)' : ''}` : r.kind === 'older' ? (r.n === 1 ? `step ${r.j0}` : `steps ${r.j1}–${r.j0}`) : r.kind === 'total' ? (a.parts.kind === 'scale' ? 'total = s' : 'total = Δθ') : ''
      }));
    }
    const WH = 24 + 7 * 22 + 4;
    function waterfallSVG(a, o) {
      const D = PG.dg({}), rows = wrows(a), nm = axes(), kind = a.parts.kind, pos = kind === 'scale', col = COLOR[a.key];
      const pan = [{ x0: 118, w: 170, vx: 352 }, { x0: 362, w: 170, vx: 636 }];
      let h = D.lab(108, 14, kind === 'eigen' ? 'part' : 'gradient from', 'h', 'end');
      pan.forEach((pn, i) => {
        let cum = 0, mx = 1e-300;
        rows.forEach(r => { if (!r.c || r.total) return; mx = Math.max(mx, Math.abs(cum), Math.abs(cum + r.c[i])); cum += r.c[i]; });
        mx = Math.max(mx, Math.abs(rows[6].c[i]));
        pn.z = pos ? pn.x0 : pn.x0 + pn.w / 2; pn.s = (pos ? pn.w : pn.w / 2) / mx;
        h += D.lab(pn.x0 + pn.w / 2 + 32, 14, `${pos ? 's' : 'Δθ'} along ${nm[i]}`, 'h') + `<path class="pg-e" d="M${pn.z} 22 V${WH - 2}"/>`;
      });
      const cum = [0, 0];
      rows.forEach((r, ri) => {
        const y = 24 + ri * 22;
        if (!r.c) {   // empty rows keep the height the same for every optimizer and every step
          if (kind === 'single' && ri === 2) h += D.lab(320, y + 13, 'Gradient descent has no memory: only this step\'s gradient counts.', 's');
          if (kind === 'eigen' && ri === 3) h += D.lab(320, y + 13, 'No memory either: the parts are the two curvature directions of H.', 's');
          return;
        }
        let g = `<g data-id="${r.id}" class="op-wrow"><rect x="0" y="${y}" width="640" height="20" fill="transparent"/>` + D.lab(108, y + 14, esc(r.label), r.total ? '' : 's', 'end');
        pan.forEach((pn, i) => {
          const a0 = r.total ? 0 : cum[i], a1 = r.total ? r.c[i] : cum[i] + r.c[i];
          const x0 = pn.z + pn.s * Math.min(a0, a1), w = Math.max(1.5, pn.s * Math.abs(a1 - a0));
          g += `<g class="pg-n pg-c-${r.total ? 'slate' : col}${o.sel === r.id ? ' on' : ''}"><rect x="${x0.toFixed(1)}" y="${y + 2}" width="${w.toFixed(1)}" height="16" rx="3"/></g>` + D.lab(pn.vx, y + 14, esc(F(r.c[i], 3)), 's', 'end');
        });
        h += g + '</g>';
        if (!r.total) { cum[0] += r.c[0]; cum[1] += r.c[1]; }
      });
      return D.svg(WH, h, 'The parts of the step and their total');
    }
    const wfTitle = a => ({ memory: 'Where the step comes from · <b>the parts add up to Δθ</b>', scale: 'Where the rate comes from · <b>s adds up the squared gradients</b>', single: 'Where the step comes from · <b>this gradient only</b>', eigen: 'The Newton step · <b>split along the curvature directions of H</b>' }[a.parts.kind]);
    function guessHTML() {
      if (st.on.size < 2) return '<p class="op-empty">Switch on at least two optimizers to race.</p>';
      const R = A.rank(paths, fmin, st.N, { by: 'race' }), W = R.winners, C = PG.col(), sh = k => A.OPT[k].short;
      const answer = mask => {
        const names = W.map(sh).join(' and '), top = R.rows[0], ok = W.includes(st.guess);
        const what = !W.length ? 'Nobody wins: every optimizer diverged.' : top.hit >= 0 ? `${names} ${W.length > 1 ? 'tie' : 'wins'}: within 10⁻³ of the lowest loss at step ${top.hit}.` : `Nobody got within 10⁻³ in ${st.N} steps; ${names} ${W.length > 1 ? 'end' : 'ends'} lowest.`;
        const verdict = mask ? '&nbsp;' : `${ok ? 'Right! ' : `Not this time (you picked ${sh(st.guess)}). `}${what} Score ${st.score[0]} of ${st.score[1]}. Move the start or change the surface for a new race.`;
        return `<div class="pg-verdict" style="--c:var(--p-${mask ? 'slate' : ok ? 'green' : 'rose'})">${verdict}</div><table class="op-rank"><tr><th>#</th><th>Optimizer</th><th>Within 10⁻³</th><th>Loss at step ${st.N}</th></tr>${R.rows.map((r, i) => mask ? '<tr><td>–</td><td>–</td><td>–</td><td>–</td></tr>' : `<tr><td>${i + 1}</td><td><i style="--c:var(--p-${COLOR[r.k]})"></i>${sh(r.k)}</td><td>${r.div ? 'diverged' : r.hit >= 0 ? `at step ${r.hit}` : 'never'}</td><td class="n">${F(r.f, 4)}</td></tr>`).join('')}</table>`;
      };
      if (st.guess == null) return `<div class="pg-gwrap op-gbox"><div class="pg-ghide" aria-hidden="true" inert>${answer(true)}</div>${PG.guessCard({ question: `Which optimizer wins the race over ${st.N} steps?`, options: [...st.on].map(k => [k, sh(k), COLOR[k]]), score: st.score })}</div>`;
      return `<div class="op-gbox">${answer(false)}</div>`;
    }
    function renderPanel() {
      if (st.mx === 'classic') { if (panelSig) { panel.innerHTML = ''; panelSig = ''; } return; }
      const sel = insp.active(), sig = [st.mx, st.io, st.mx === 'guess' ? '' : st.t, st.rev, st.guess, st.score.join(), gen, st.N, sel && sel.kind === 'box' ? sel.id : '', storyT ? 1 : 0].join('|');
      if (sig === panelSig) return;
      panelSig = sig;
      let h = `<p class="op-hint">${MODES.find(m => m[0] === st.mx)[2]}</p>`;
      if (st.mx === 'guess') { panel.innerHTML = h + guessHTML(); return; }
      const a = anat();
      if (!a) { panel.innerHTML = h + `<p class="op-empty">${st.on.size ? 'This path has no updates.' : 'Switch on at least one optimizer.'}</p>`; return; }
      const n = paths[st.io].length - 1, s = SEQ[st.io], last = s.length - 1, o = { sel: sel && sel.kind === 'box' ? sel.id : null };
      h += `<div class="op-who" role="group" aria-label="Optimizer to look inside">${[...st.on].map(k => `<button type="button" class="btn" data-io="${k}" aria-pressed="${k === st.io}" style="--c:var(--p-${COLOR[k]})"><i></i>${A.OPT[k].short}</button>`).join('')}</div>`;
      if (st.mx === 'story') {
        o.dim = new Set(s.slice(st.rev + 1)); o.cur = st.rev >= 0 ? s[st.rev] : null;
        h += `<div class="op-bar"><button type="button" class="btn primary" data-act="play">${storyT ? 'Pause' : 'Replay'}</button><button type="button" class="btn" data-act="back">‹ Step</button><button type="button" class="btn" data-act="fwd">Step ›</button><button type="button" class="btn" data-act="reset">Reset</button><span>update ${a.k} of ${n} · box ${st.rev + 1} of ${s.length}</span></div>`;
      } else h += `<div class="op-bar"><button type="button" class="btn" data-act="kprev">‹ Previous update</button><button type="button" class="btn" data-act="knext">Next update ›</button><span>update ${a.k} of ${n}</span></div>`;
      h += `<p class="pg-dh">Block diagram · <b>${esc(A.OPT[st.io].name)}</b> · update ${a.k}</p>` + diagramSVG(a, o);
      const wdim = st.mx === 'story' && st.rev < s.indexOf('step');
      h += `<p class="pg-dh">${wfTitle(a)}</p><div class="op-wf${wdim ? ' op-dim' : ''}">${waterfallSVG(a, o)}</div>`;
      panel.innerHTML = h;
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
      board.innerHTML = st.mx === 'classic' ? boardHTML() : '';
      renderPanel();
    }
    // the paths in drawing order: in Inside and Step by step the one looked inside goes on top, the others faded
    const order = () => (focus() ? [...st.on].sort((a, b) => (a === st.io) - (b === st.io)) : [...st.on]);
    const fade = k => (focus() && k !== st.io ? 0.35 : 1);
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
      // paths (none before the guess)
      const sel = insp.active(), tS = shownT();
      if (!hidden()) order().forEach(k => {
        const p = paths[k], col = C[COLOR[k]], n = Math.min(tS, p.length - 1), clipX = x => M.clamp(x, -1e4, 1e4);
        ctx.globalAlpha = fade(k);
        ctx.beginPath(); for (let i = 0; i <= n; i++) { const px = clipX(v.X(p[i].x[0])), py = clipX(v.Y(p[i].x[1])); i ? ctx.lineTo(px, py) : ctx.moveTo(px, py); }
        ctx.strokeStyle = PG.rgba(C.surface, 0.8); ctx.lineWidth = 4.5; ctx.stroke(); ctx.strokeStyle = col; ctx.lineWidth = 2.2; ctx.stroke();
        if (n < 160) for (let i = 1; i <= n; i++) { ctx.beginPath(); ctx.arc(v.X(p[i].x[0]), v.Y(p[i].x[1]), 2.2, 0, 7); ctx.fillStyle = col; ctx.fill(); }
        const cur = p[n]; ctx.beginPath(); ctx.arc(v.X(cur.x[0]), v.Y(cur.x[1]), 6, 0, 7); ctx.fillStyle = col; ctx.fill(); ctx.strokeStyle = C.surface; ctx.lineWidth = 2; ctx.stroke();
        ctx.globalAlpha = 1;
      });
      // start marker
      const s0 = st.start, spx = v.X(s0[0]), spy = v.Y(s0[1]);
      ctx.beginPath(); ctx.arc(spx, spy, 8, 0, 7); ctx.fillStyle = C.surface; ctx.fill(); ctx.strokeStyle = C.ink; ctx.lineWidth = 2.2; ctx.stroke();
      ctx.beginPath(); ctx.arc(spx, spy, 3, 0, 7); ctx.fillStyle = C.ink; ctx.fill();
      PG.text(ctx, 'start', spx + 11, spy - 9, { C, size: 11.5, bold: true, halo: true });
      // the selected step: actual step vs the plain gradient step
      if (!focus() && !hidden() && sel && sel.kind === 'step' && paths[sel.opt] && paths[sel.opt][sel.k]) {
        const q = paths[sel.opt][sel.k], prev = paths[sel.opt][sel.k - 1], col = C[COLOR[sel.opt]];
        const a = prev.x, lr = q.info.lr, gs = [a[0] - lr * q.info.g[0], a[1] - lr * q.info.g[1]];
        ctx.setLineDash([5, 4]); PG.arrow(ctx, v.X(a[0]), v.Y(a[1]), v.X(gs[0]), v.Y(gs[1]), { color: C.ink, lw: 1.8, head: 8 }); ctx.setLineDash([]);
        PG.arrow(ctx, v.X(a[0]), v.Y(a[1]), v.X(q.x[0]), v.Y(q.x[1]), { color: col, lw: 3.2, head: 10 });
        ctx.beginPath(); ctx.arc(v.X(a[0]), v.Y(a[1]), 9, 0, 7); ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.stroke();
      }
      // Inside and Step by step: the update being looked at, drawn as far as the boxes lit so far
      if (focus()) { const a = anat(); if (a) drawUpdate(ctx, v, C, a); }
      if (sel && sel.kind === 'pt') {
        const x = sel.x, g = S.g(x[0], x[1]), gl = Math.hypot(g[0], g[1]) || 1, len = 0.09 * Math.min(S.box.x1 - S.box.x0, S.box.y1 - S.box.y0);
        PG.arrow(ctx, v.X(x[0]), v.Y(x[1]), v.X(x[0] - len * g[0] / gl), v.Y(x[1] - len * g[1] / gl), { color: C.ink, lw: 2.2, head: 8 });
        ctx.beginPath(); ctx.arc(v.X(x[0]), v.Y(x[1]), 4, 0, 7); ctx.fillStyle = C.ink; ctx.fill();
      }
      const axl = axes();
      PG.text(ctx, axl[0] + ' →', f.w - 12, f.h - 14, { C, size: 11, align: 'right', halo: true, color: C.ink2 });
      PG.text(ctx, '↑ ' + axl[1], 12, 16, { C, size: 11, halo: true, color: C.ink2 });
      if (hidden()) PG.text(ctx, 'The race is hidden until you guess.', f.w / 2, f.h - 14, { C, size: 12, bold: true, align: 'center', halo: true });
    }
    function drawUpdate(ctx, v, C, a) {
      const s = SEQ[a.key], lit = id => st.mx === 'inside' || st.rev >= s.indexOf(id), col = C[COLOR[a.key]];
      if (st.mx === 'story' && st.rev < 0) return;
      const P0 = [v.X(a.th0[0]), v.Y(a.th0[1])], P1 = [v.X(a.th1[0]), v.Y(a.th1[1])];
      ctx.beginPath(); ctx.arc(P0[0], P0[1], 9, 0, 7); ctx.strokeStyle = col; ctx.lineWidth = 2.4; ctx.stroke();
      if (lit('g')) {
        const gs = [v.X(a.th0[0] - a.lr * a.g[0]), v.Y(a.th0[1] - a.lr * a.g[1])];
        ctx.setLineDash([5, 4]); PG.arrow(ctx, P0[0], P0[1], gs[0], gs[1], { color: C.ink, lw: 1.8, head: 8 }); ctx.setLineDash([]);
        PG.text(ctx, '−ηg', gs[0] + 8, gs[1] - 8, { C, size: 11.5, bold: true, halo: true });
      }
      if (lit('step')) {
        PG.arrow(ctx, P0[0], P0[1], P1[0], P1[1], { color: col, lw: 3.2, head: 10 });
        PG.text(ctx, 'Δθ', P1[0] + 9, P1[1] + 10, { C, size: 11.5, bold: true, halo: true, color: col });
      }
      if (lit('th1')) { ctx.beginPath(); ctx.arc(P1[0], P1[1], 6, 0, 7); ctx.fillStyle = col; ctx.fill(); ctx.strokeStyle = C.surface; ctx.lineWidth = 2; ctx.stroke(); }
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
      const tS = shownT();
      if (!hidden()) order().forEach(k => {
        const p = paths[k], col = C[COLOR[k]], m = Math.min(tS, p.length - 1);
        ctx.globalAlpha = fade(k);
        ctx.beginPath();
        for (let i = 0; i <= m; i++) { const [u, w] = toUW(p[i].x[0], p[i].x[1]); if (Math.abs(u) > 0.6 || Math.abs(w) > 0.6) break; const q = pr(u, w, zOf(p[i].x[0], p[i].x[1], g) + 0.012); i ? ctx.lineTo(q.X, q.Y) : ctx.moveTo(q.X, q.Y); }
        ctx.strokeStyle = PG.rgba(C.surface, 0.85); ctx.lineWidth = 4.5; ctx.stroke(); ctx.strokeStyle = col; ctx.lineWidth = 2.4; ctx.stroke();
        const cur = p[m], [u, w] = toUW(cur.x[0], cur.x[1]);
        if (Math.abs(u) <= 0.6 && Math.abs(w) <= 0.6) { const q = pr(u, w, zOf(cur.x[0], cur.x[1], g) + 0.012); ctx.beginPath(); ctx.arc(q.X, q.Y, 5.5, 0, 7); ctx.fillStyle = col; ctx.fill(); ctx.strokeStyle = C.surface; ctx.lineWidth = 1.6; ctx.stroke(); }
        ctx.globalAlpha = 1;
      });
      S.minima.forEach(mm => { const [u, w] = toUW(mm[0], mm[1]); const q = pr(u, w, zOf(mm[0], mm[1], g) + 0.01); ctx.beginPath(); ctx.arc(q.X, q.Y, 5, 0, 7); ctx.fillStyle = C.gold; ctx.fill(); ctx.strokeStyle = C.ink; ctx.lineWidth = 1.2; ctx.stroke(); });
      PG.text(ctx, hidden() ? 'The race is hidden until you guess. Drag to rotate.' : focus() ? 'Switch the view to the contour map to see the step drawn. Drag to rotate.' : 'Height: log of the loss above its minimum. Drag to rotate.', 10, f.h - 12, { C, size: 11, halo: true, color: C.ink2 });
    }

    /* ---------- the loss chart ---------- */
    let chartGeom = null;
    function drawChart(C) {
      if (!chart.visible()) return;
      const f = chart.fit(), ctx = f.ctx, pad = { l: 44, r: 10, t: 24, b: 24 };
      ctx.fillStyle = C.surface; ctx.fillRect(0, 0, f.w, f.h);
      if (hidden()) { chartGeom = null; PG.text(ctx, 'The loss curves appear after your guess.', f.w / 2, f.h / 2, { C, size: 12, align: 'center', color: C.ink2 }); return; }
      let lo = Infinity, hi = -Infinity;
      st.on.forEach(k => paths[k].forEach(q => { if (isFinite(q.f)) { const v = Math.log10(gap(q.f)); lo = Math.min(lo, v); hi = Math.max(hi, v); } }));
      if (!isFinite(lo)) return;
      lo = Math.max(lo, hi - 14); if (hi - lo < 1) lo = hi - 1;
      const X = i => pad.l + (f.w - pad.l - pad.r) * i / st.N, Y = v => pad.t + (f.h - pad.t - pad.b) * (hi - v) / (hi - lo);
      chartGeom = { X, pad, w: f.w };
      ctx.strokeStyle = C.line; ctx.lineWidth = 1; ctx.font = `600 10px ${C.font}`; ctx.fillStyle = C.ink2; ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
      for (let e = Math.ceil(lo); e <= Math.floor(hi); e += Math.max(1, Math.ceil((hi - lo) / 6))) { ctx.beginPath(); ctx.moveTo(pad.l, Y(e)); ctx.lineTo(f.w - pad.r, Y(e)); ctx.stroke(); ctx.fillText('1e' + e, pad.l - 4, Y(e)); }
      ctx.textAlign = 'center'; ctx.fillText('step', (pad.l + f.w - pad.r) / 2, f.h - 8); ctx.fillText('0', X(0), f.h - 8); ctx.fillText(String(st.N), X(st.N), f.h - 8);
      order().forEach(k => { const p = paths[k]; ctx.globalAlpha = fade(k); ctx.beginPath(); p.forEach((q, i) => { if (!isFinite(q.f)) return; const yv = Y(M.clamp(Math.log10(gap(q.f)), lo, hi)); i ? ctx.lineTo(X(i), yv) : ctx.moveTo(X(i), yv); }); ctx.strokeStyle = C[COLOR[k]]; ctx.lineWidth = 2; ctx.stroke(); ctx.globalAlpha = 1; });
      const tL = focus() ? (curK() || st.t) : st.t;
      ctx.strokeStyle = C.ink; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(X(tL), pad.t); ctx.lineTo(X(tL), f.h - pad.b); ctx.stroke(); ctx.setLineDash([]);
    }

    /* ---------- pointer ---------- */
    function nearestStep(px, py) {
      if (hidden()) return null;
      const f = map.fit(), v = mapView(f), tS = shownT(); let best = null, bd = 9;
      st.on.forEach(k => { const p = paths[k]; for (let i = 1; i <= Math.min(tS, p.length - 1); i++) { const d = Math.hypot(v.X(p[i].x[0]) - px, v.Y(p[i].x[1]) - py); if (d < bd) { bd = d; best = { kind: 'step', opt: k, k: i, id: k + ':' + i }; } } });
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
        // Inside and Step by step: a dot on a path picks that optimizer and that update
        if (s && focus()) { st.io = s.opt; st.t = s.k; stopStory(); run.stop(); st.rev = -1; scrub.set(st.t, true); insp.pin(null); save(); draw(); insp.refresh(); return; }
        insp.toggle(s || { kind: 'pt', id: v.ix(p.x).toFixed(3) + ',' + v.iy(p.y).toFixed(3), x: [v.ix(p.x), v.iy(p.y)] });
        draw();
      },
      hover: p => {
        if (st.view === '3d') return;
        const v = mapView(map.fit()), s = nearestStep(p.x, p.y), nearStart = Math.hypot(v.X(st.start[0]) - p.x, v.Y(st.start[1]) - p.y) < 12;
        map.el.style.cursor = nearStart ? 'grab' : s ? 'pointer' : 'crosshair';
        const pt = { kind: 'pt', id: v.ix(p.x).toFixed(2) + ',' + v.iy(p.y).toFixed(2), x: [v.ix(p.x), v.iy(p.y)] };
        insp.hover(focus() ? pt : (s || pt));
        if (!insp.pinned) draw();
      },
      leave: () => { insp.hover(null); if (!insp.pinned) draw(); }
    });
    PG.pointer(chart.el, { click: p => { if (!chartGeom || hidden()) return; const t = Math.round((p.x - chartGeom.pad.l) / (chartGeom.w - chartGeom.pad.l - chartGeom.pad.r) * st.N); run.stop(); stopStory(); st.rev = -1; st.t = M.clamp(t, focus() ? 1 : 0, st.N); scrub.set(st.t, true); draw(); insp.refresh(); } });
    map.el.addEventListener('keydown', e => {
      if (hidden()) return;
      if (focus()) { if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') { e.preventDefault(); stepK(e.key === 'ArrowRight' ? 1 : -1); } return; }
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
      const nm = axes();
      return { kicker: `The point (${nm[0]}, ${nm[1]}) = (${F(x[0], 3)}, ${F(x[1], 3)})`, title: 'Slope and curvature here',
        body: `<p>The arrow points downhill, along −∇f. Here the surface ${kind}.${isFinite(cond) ? ` The curvatures differ by a factor of ${F(cond, 3)} (the local condition number): the larger it is, the more gradient descent zig-zags.` : ''}</p>`,
        tex: [`f=${T.n(f, 4)},\\quad \\nabla f=${T.vec(g, 3)}`, `H=\\nabla^2 f=${T.mat(H, 2)},\\quad \\lambda_{1,2}=${T.n(ev[0], 3)},\\ ${T.n(ev[1], 3)}`],
        rows: [['|∇f|', F(Math.hypot(g[0], g[1]), 4)], ['largest stable GD rate 2/λ_max', ev[0] > 0 ? F(2 / ev[0], 4) : '–']] };
    }
    const classicIdle = () => ({ kicker: S.name, title: 'The race', body: `<p>${S.note}</p><p>All optimizers start at the same point with their own learning rate η. Click any dot on a path to see how that step was computed; hover the map to read the slope and curvature there.</p>`, tex: [...st.on].flatMap(k => RULE[k]) });
    // a mode with no box chosen: the update as a whole, or the guess
    function modeIdle() {
      const C = PG.col();
      if (st.mx === 'guess') {
        if (st.on.size < 2) return { kicker: 'Guess the winner', title: 'Two or more racers', body: '<p>Switch on at least two optimizers under Optimizers.</p>' };
        if (hidden()) return { kicker: 'Guess the winner', title: 'Make your guess', body: '<p>The paths, the loss chart and the leaderboard stay hidden until you guess. You can still hover the map to read the slope and the curvature anywhere, and read each optimizer\'s learning rate in the settings.</p><p>Things to weigh: is the valley narrow (plain gradient descent zig-zags)? Do the slopes differ a lot in size (adaptive rates help)? Does the race start near a saddle or on a plateau?</p>', tex: [...st.on].flatMap(k => RULE[k]) };
        const R = A.rank(paths, fmin, st.N, { by: 'race' }), W = R.winners;
        return { kicker: 'Guess the winner', title: W.length ? `${W.map(k => A.OPT[k].name).join(' and ')} ${W.length > 1 ? 'tie' : 'wins'}` : 'Nobody wins', color: W.length ? C[COLOR[W[0]]] : C.rose,
          body: `<p>${S.note}</p><p>The first optimizer whose loss comes within 10⁻³ of the lowest loss wins; if nobody gets there in ${st.N} steps, the lowest loss at the end wins. Click any dot on a path to see how that step was computed.</p>`,
          rows: R.rows.map((r, i) => [`${i + 1}. ${A.OPT[r.k].short}`, r.div ? 'diverged' : r.hit >= 0 ? `within 10⁻³ at step ${r.hit}` : `loss ${F(r.f, 4)} at step ${st.N}`]) };
      }
      const a = anat();
      if (!a) return { kicker: 'Inside the update', title: 'No optimizer', body: '<p>Switch on at least one optimizer under Optimizers.</p>' };
      const nt = a.key === 'newton', step = nt ? `-${T.n(a.lr, 3)}\\,u` : `-r\\odot u=-${vecT(a.r, 4)}\\odot${vecT(a.u)}`;
      return { kicker: `${A.OPT[a.key].name} · update ${a.k} of ${paths[a.key].length - 1}`, color: C[COLOR[a.key]], title: 'Step = −rate × direction',
        body: `<p>Every optimizer here does the same two things: it builds a <b>direction</b> u (the top lane of the diagram) and a <b>rate</b> r for each coordinate (the bottom lane), then steps Δθ = −r ⊙ u, where ⊙ multiplies coordinate by coordinate.${nt ? ' Newton\'s method builds its direction from the curvature, u = (H + λI)⁻¹ g, and its rate is η.' : ''}</p><p>${WHY[a.key]}</p>`,
        tex: [].concat(RULE[a.key], `\\Delta\\theta=${step}=${vecT(a.d, 4)}`),
        rows: [['loss before → after', `${F(a.f0, 5)} → ${F(a.f1, 5)}`], ['step length', F(a.len, 4)]],
        foot: st.mx === 'story' ? 'Press Play, or Step ›, to light the boxes in order.' : 'Click any box or bar for its math. Click a dot on a path to look inside that update.' };
    }
    function boxCard(id) {
      const a = anat(); if (!a) return null;
      const key = a.key, C = PG.col(), k = a.k, hp = a.hp, mu = T.n(hp.mu, 2), sq = v => v.map(x => x * x);
      const card = (what, title, body, tex, rows) => ({ kicker: `${A.OPT[key].name} · update ${k} · ${what}`, color: C[COLOR[key]], title, body: `<p>${body}</p>`, tex, rows });
      if (id[0] === 'p') return partCard(a, id, card);
      if (!SEQ[key].includes(id)) return null;
      if (id === 'th0') return card('position', 'Where this update starts', `The parameters after ${k - 1} update${k === 2 ? '' : 's'}${k === 1 ? ' (the start point)' : ''}. The loss here is ${F(a.f0, 5)}.`, `\\theta_{${k - 1}}=${vecT(a.th0)}`);
      if (id === 'g') return card('gradient', 'The gradient: the slope here', 'The gradient points uphill, so every optimizer moves against it.' + (a.batch ? ` This is the gradient of a random minibatch of ${a.batch.length} points (indices ${a.batch.join(', ')}), not of the whole loss.` : !S.stochastic && st.noise ? ' Gradient noise is on: Gaussian noise was added to the true gradient.' : ''), `g_{${k}}=\\nabla f(\\theta_{${k - 1}})=${vecT(a.g)}`, [['|g|', F(a.gnorm, 4)]]);
      if (id === 'u1' && key === 'adam') return card('first moment', 'The mean m: an average of gradients', 'm mixes the new gradient into a running average that forgets old gradients by a factor β₁ per step. It plays the role of momentum\'s velocity, scaled by 1 − β₁.', `m_{${k}}=\\beta_1 m_{${k - 1}}+(1-\\beta_1)\\,g_{${k}}=${T.n(hp.b1, 3)}${vecT(a.mPrev, 4)}+${T.n(1 - hp.b1, 3)}${vecT(a.g)}=${vecT(a.m, 4)}`);
      if (id === 'u1') return card('velocity', 'The velocity: a running sum of gradients', 'v adds the new gradient to μ times the old velocity. Gradients that keep pointing the same way pile up; gradients that flip sign cancel.' + (k === 1 ? ' At the first update the buffer starts at the gradient itself, as in PyTorch.' : ''), k === 1 ? `v_{1}=g_{1}=${vecT(a.v)}` : `v_{${k}}=\\mu\\,v_{${k - 1}}+g_{${k}}=${mu}${vecT(a.vPrev)}+${vecT(a.g)}=${vecT(a.v)}`);
      if (id === 'u2' && key === 'nesterov') return card('look-ahead', 'Look ahead', 'Nesterov adds μ v once more to the gradient: it steps as if it had already moved along the velocity, so it brakes earlier when the slope turns.', `u=g_{${k}}+\\mu\\,v_{${k}}=${vecT(a.g)}+${mu}${vecT(a.v)}=${vecT(a.u)}`);
      if (id === 'u2' && key === 'adam') return card('bias correction', 'The corrected mean m̂', 'm starts at zero, so its early values are too small. Dividing by 1 − β₁ᵏ fixes that; as k grows the factor goes to 1.', `\\hat m_{${k}}=\\frac{m_{${k}}}{1-\\beta_1^{${k}}}=\\frac{${vecT(a.m, 4)}}{${T.n(a.c1, 4)}}=${vecT(a.mh, 4)}`);
      if (id === 'u2') return card('Newton direction', 'The direction: solve the local quadratic model', 'Solving (H + λI) u = g gives the step to the minimum of the local quadratic model (exactly, when λ = 0). Directions of low curvature get long steps, steep ones short steps.', `u=(H+\\lambda I)^{-1}g=${T.mat(a.Hd, 3)}^{-1}${vecT(a.g)}=${vecT(a.u)}`);
      if (id === 'r1' && key === 'newton') return card('curvature', 'The Hessian H: the curvature here', `H holds the second derivatives. Its eigenvalues are the curvatures along two perpendicular directions: ${a.eig[1] > 0 ? 'both positive, so the surface is a bowl here.' : a.eig[0] < 0 ? 'both negative, so the surface is a hilltop here.' : 'one positive and one negative, so the surface is a saddle here.'}`, [`H=\\nabla^2 f(\\theta_{${k - 1}})=${T.mat(a.H, 3)}`, `\\lambda_1=${T.n(a.eig[0], 3)},\\quad \\lambda_2=${T.n(a.eig[1], 3)}`]);
      if (id === 'r1' && key === 'adam') return card('second moment', 'The mean square v', 'v is a running average of squared gradients, one per coordinate: how large the slope has been lately in each direction, whatever its sign.', `v_{${k}}=\\beta_2 v_{${k - 1}}+(1-\\beta_2)\\,g_{${k}}^2=${T.n(hp.b2, 4)}${vecT(a.vPrev, 5)}+${T.n(1 - hp.b2, 4)}${vecT(sq(a.g), 4)}=${vecT(a.v, 5)}`);
      if (id === 'r1' && key === 'adagrad') return card('sum of squares', 'The sum of squared gradients s', 's adds up every squared gradient so far, one per coordinate. It only grows, so the rate it sets only shrinks.', `s_{${k}}=s_{${k - 1}}+g_{${k}}^2=${vecT(a.sPrev, 4)}+${vecT(sq(a.g), 4)}=${vecT(a.s, 4)}`);
      if (id === 'r1') return card('average of squares', 'The average of squared gradients s', 's forgets old squared gradients by a factor ρ per step, so it tracks how large the slope has been lately in each coordinate.', `s_{${k}}=\\rho\\,s_{${k - 1}}+(1-\\rho)\\,g_{${k}}^2=${T.n(hp.rho, 3)}${vecT(a.sPrev, 4)}+${T.n(1 - hp.rho, 3)}${vecT(sq(a.g), 4)}=${vecT(a.s, 4)}`);
      if (id === 'r2' && key === 'newton') return card('damping', 'Damping: H + λI', `λ is raised until H + λI is positive definite, so the step goes downhill even at a saddle or a hilltop. Its smallest eigenvalue is now λ₂ + λ = ${F(a.minEig, 4)}.`, [`\\lambda=${T.n(a.lam, 4)}`, `H+\\lambda I=${T.mat(a.Hd, 3)}`]);
      if (id === 'r2' && key === 'adam') return card('rate', 'A rate for each coordinate', 'The bias-corrected mean square v̂ sets the rate: coordinates with large gradients lately get small rates. So Adam\'s steps are about η long in every coordinate, whatever the scale of the gradient.', [`\\hat v_{${k}}=\\frac{v_{${k}}}{1-\\beta_2^{${k}}}=${vecT(a.vh, 5)}`, `r_i=\\frac{\\eta}{\\sqrt{\\hat v_i}+\\epsilon}=\\frac{${T.n(a.lr, 4)}}{\\sqrt{\\hat v_i}+10^{-8}}:\\ ${vecT(a.r, 4)}`]);
      if (id === 'r2' && (key === 'adagrad' || key === 'rmsprop')) return card('rate', 'A rate for each coordinate', 'Each coordinate gets its own rate: η divided by the root of s. Steep coordinates get small rates, flat ones large rates.', `r_i=\\frac{\\eta}{\\sqrt{s_i}+\\epsilon}=\\frac{${T.n(a.lr, 4)}}{\\sqrt{s_i}+10^{-8}}:\\ ${vecT(a.r, 4)}`);
      if (id === 'r2') return card('rate', 'The learning rate η', 'One rate for every coordinate, set by the slider under the optimizer\'s name.', `r=\\eta=${T.n(a.lr, 4)}`);
      if (id === 'step') return card('step', 'The step', 'The colored arrow on the map. The dashed arrow is plain gradient descent, −η g, with the same η: compare the two.', key === 'newton' ? `\\Delta\\theta=-\\eta\\,u=-${T.n(a.lr, 3)}${vecT(a.u)}=${vecT(a.d, 4)}` : `\\Delta\\theta=-r\\odot u=-${vecT(a.r, 4)}\\odot${vecT(a.u)}=${vecT(a.d, 4)}`,
        [['step length', F(a.len, 4)], ['plain gradient step −ηg', `(${F(a.gdStep[0], 4)}, ${F(a.gdStep[1], 4)})`], ['effective rate −Δθᵢ/gᵢ', a.eff.map(e => (e == null ? '–' : F(e, 4))).join(', ')]]);
      if (id === 'th1') return card('new position', 'Where the update lands', `The new parameters. The loss went from ${F(a.f0, 5)} to ${F(a.f1, 5)}${a.f1 > a.f0 ? ': up, so this step overshot.' : '.'}`, `\\theta_{${k}}=\\theta_{${k - 1}}+\\Delta\\theta=${vecT(a.th0)}+${vecT(a.d, 4)}=${vecT(a.th1)}`, [['loss change', F(a.df, 5)]]);
      return null;
    }
    function partCard(a, id, card) {
      const rows = wrows(a), r = rows.find(x => x.id === id); if (!r) return null;
      const kind = a.parts.kind, key = a.key, k = a.k;
      if (r.total) {
        const sum = r.sum;
        return card('the parts add up', kind === 'scale' ? 'The parts add up to s' : 'The parts add up to the step', kind === 'scale' ? 'Add the rows above and you get s, the scale that sets the rate.' : kind === 'eigen' ? 'The two parts add up to the Newton step.' : 'Add the rows above and you get the step Δθ.', null, [['sum of the rows', `(${F(sum[0], 5)}, ${F(sum[1], 5)})`], [kind === 'scale' ? 's' : 'Δθ', `(${F(r.c[0], 5)}, ${F(r.c[1], 5)})`]]);
      }
      if (kind === 'eigen') {
        const t = r.t, i = t.j + 1;
        return card(`part ${i}`, `Along curvature direction ${i}`, 'Newton divides the gradient\'s component along each curvature direction by that direction\'s curvature (plus λ). Flat directions get long steps; steep ones short steps.', [`H e_{${i}}=\\lambda_{${i}}e_{${i}},\\quad e_{${i}}=${vecT(t.e)},\\ \\lambda_{${i}}=${T.n(t.ev, 3)}`, `-\\eta\\,\\frac{e_{${i}}\\cdot g}{\\lambda_{${i}}+\\lambda}\\,e_{${i}}=-${T.n(a.lr, 3)}\\cdot(${T.n(t.w, 4)})\\,e_{${i}}=${vecT(t.c, 4)}`]);
      }
      const what = kind === 'scale' ? 'squared gradient' : 'gradient';
      if (r.t) {
        const t = r.t, gj = paths[key][t.j].info.g;
        return card(`part from step ${t.j}`, `The ${what} from step ${t.j}`, kind === 'single' ? 'Gradient descent uses only the gradient of this step.' : kind === 'scale' ? `Its weight w ${key === 'adagrad' ? 'is 1: AdaGrad never forgets' : 'shrinks by ρ for each step back'}.` : `Its weight w ${key === 'adam' ? 'shrinks by β₁ for each step back; the weights of all past gradients add up to 1' : 'shrinks by μ for each step back'}.`,
          [`${WF[key]}=${T.n(t.w, 5)}\\quad(k=${k},\\ j=${t.j}),\\qquad g_{${t.j}}=${vecT(gj)}`, `${PF[key]}=${vecT(t.c, 4)}`]);
      }
      const j0 = r.j0, j1 = r.j1, sw = r.w;
      return card('older parts', `The ${what}s from steps ${j1} to ${j0}`, `The ${r.n} oldest ${what}s together. Their weights are small: each step back multiplies the weight by ${key === 'adam' ? 'β₁' : key === 'rmsprop' ? 'ρ' : key === 'adagrad' ? '1 (AdaGrad never forgets)' : 'μ'}.`,
        `\\sum_{j=${j1}}^{${j0}} ${PF[key]}=${vecT(r.c, 4)}`, [['gradients in this row', String(r.n)], ['their total weight Σw', F(sw, 5)]]);
    }
    const insp = PG.inspector(L.insp, {
      same: (a, b) => a && b && a.kind === b.kind && a.id === b.id,
      idle: () => (st.mx === 'classic' ? classicIdle() : modeIdle()),
      explain: sel => {
        if (sel.kind === 'pt') return explainPoint(sel);
        if (sel.kind === 'step') return st.mx === 'classic' || (st.mx === 'guess' && !hidden()) ? explainStep(sel) || classicIdle() : modeIdle();
        if (sel.kind === 'box' && focus()) {
          const c = boxCard(sel.id);
          if (!c) return modeIdle();
          if (st.mx === 'story') { const s = SEQ[st.io], i = s.indexOf(sel.id); if (i >= 0) c.kicker = `Box ${i + 1} of ${s.length} · ` + c.kicker; }
          return c;
        }
        return st.mx === 'classic' ? classicIdle() : modeIdle();
      },
      onPin: () => draw()
    });

    /* ---------- start ---------- */
    buildSurfaceControls();
    if (P.lrs) P.lrs.split(',').forEach(t => { const [k, v] = t.split(':'); if (KEYS.includes(k) && +v > 0) st.lr[k] = +v; });
    rebuild(true);
    const offR = PG.onResize(L.stage, () => { L.stage.classList.toggle('op-wide', st.mx !== 'classic' && L.stage.clientWidth > 1100); draw(); }), offT = PG.onTheme(() => { field = field && Object.assign(field, { img: null }); draw(); });
    api.about(`<h2>How to use this lab</h2>
<ul><li><b>Pick a surface</b> and the optimizers to race. Each has its own learning rate η (the slider under its name; the default is a sensible value for that surface).</li>
<li><b>Move the start</b> by dragging the white start marker, or Shift-click anywhere on the map. All paths recompute at once.</li>
<li><b>Replay and scrub.</b> Play animates the race from step 0; the "Show up to step" slider, or a click on the loss chart, jumps to any step.</li>
<li><b>Inspect.</b> Click a dot on a path to pin that step: the Inspector shows the update with every number, and the map draws the actual step (colored arrow) next to what plain gradient descent would have done (dashed arrow). Hover the map for the gradient and the curvature (Hessian eigenvalues) at any point.</li>
<li><b>3-D view.</b> Switch the view to see the same surface in perspective; drag to rotate.</li>
<li><b>Modes.</b> The tabs above the lab pick a mode. <i>Classic</i> is the race. <i>Inside the update</i> opens one update of one optimizer as a block diagram with its real numbers: every optimizer builds a direction u and a rate r for each coordinate and steps Δθ = −r ⊙ u. The bars under the diagram show which past gradients the step is made of (for AdaGrad and RMSProp, which ones make up the scale s; for Newton's method, the two curvature directions), and they add up to the total. <i>Step by step</i> plays the same update one box at a time, in sync with the map. <i>Guess the winner</i> hides the race until you pick the optimizer you think will first get within 10⁻³ of the lowest loss; then the race plays and your score is kept. Click any box or bar for its math.</li></ul>
<h2>Things to try</h2>
<ul><li>Narrow valley, κ = 10, then κ = 100: why does gradient descent zig-zag, and which optimizer is least affected? Read the "largest stable rate 2/λ_max" on hover.</li>
<li>Raise gradient descent's η a little at a time on the narrow valley until it diverges. Compare with 2/λ_max.</li>
<li>Rosenbrock with 1000 steps: everyone finds the valley quickly; who gets to (1, 1)? Pin late Adam steps and compare m̂ and v̂.</li>
<li>Himmelblau: drag the start around the middle. Which of the four minima does each optimizer pick, and why does momentum sometimes go to a different one?</li>
<li>Saddle point with the start almost on the ridge: compare gradient descent with and without gradient noise.</li>
<li>Linear regression loss: batch size 40 (full gradient) against batch size 1. Pin steps of the batch-1 path and see the random minibatch each step used.</li>
<li>Rastrigin: every method stops in a local minimum. Move the start and see how the answer changes.</li>
<li>Inside the update, momentum on the narrow valley: step through the first ten updates and watch the bars. The gradients across the valley flip sign and cancel; the ones along it pile up.</li>
<li>Inside the update, Adam: compare the rate r at update 1 and at update 50. Why are Adam's first steps about η long whatever the gradient?</li></ul>
<p>The update rules follow the PyTorch documentation, and the paths are checked against an independent NumPy implementation.</p>`);
    return { destroy() { run.destroy(); stopStory(); offR(); offT(); insp.destroy(); modeBar.destroy(); } };
  });
})();
