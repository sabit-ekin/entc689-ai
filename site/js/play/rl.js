/* Grid world lab (#play-rl): paint a world (walls, pits, goals, wind, slip), then solve it with dynamic programming
   (policy evaluation, value iteration, policy iteration) or let an agent learn it (Monte Carlo, SARSA, expected SARSA,
   Q-learning, Dyna-Q), one method alone or two learners side by side on the same world and seed.
   The Inspector shows any cell's Bellman backup or last update with the numbers of the very tables the picture draws
   (rl-algo.js). */
(function () {
  'use strict';
  const M = window.PGM, A = window.PGA.rl, T = PG.tex, F = PG.fmt;
  const DP = ['pe', 'vi', 'pi'], LEARN = ['mc', 'sarsa', 'esarsa', 'q', 'dyna'];
  const NAMES = { pe: 'Policy evaluation', vi: 'Value iteration', pi: 'Policy iteration', mc: 'Monte Carlo control', sarsa: 'SARSA', esarsa: 'Expected SARSA', q: 'Q-learning', dyna: 'Dyna-Q' };
  const ARW = ['\\uparrow', '\\rightarrow', '\\downarrow', '\\leftarrow'], GLY = ['↑', '→', '↓', '←'];
  const GOALS = [-1, 0.5, 1, 2, 5, 10], PITS = [-100, -50, -20, -10, -5, -2, -1, -0.5];
  const pn = (x, d) => (x < 0 ? `(${T.n(x, d)})` : T.n(x, d));
  const near = (arr, v) => { let b = 0; arr.forEach((a, i) => { if (Math.abs(a - v) < Math.abs(arr[b] - v)) b = i; }); return b; };

  PG.register('rl', function (body, api) {
    const P = api.params;
    const st = {
      preset: A.PRESETS[P.p] ? P.p : 'cliff', method: NAMES[P.m] ? P.m : 'q', cmp: NAMES[P.cmp] && LEARN.includes(P.cmp) ? P.cmp : '',
      alpha: P.a != null ? +P.a : 0.5, eps: P.e != null ? +P.e : 0.1, decay: P.dc != null ? +P.dc : 1, n: P.n != null ? +P.n : 10, cap: P.cap != null ? +P.cap : 500,
      view: ['v', 'q', 'n'].includes(P.v) ? P.v : 'v', pe: P.pe === 'custom' ? 'custom' : 'random', pie: P.pie === 'exact' ? 'exact' : 'sweeps',
      seed: +P.seed || 1, tool: 'inspect', nums: P.nums !== '0', path: P.path !== '0', edited: false
    };
    if (!P.m && !P.p) { st.method = 'sarsa'; st.cmp = 'q'; }
    let g = A.fromPreset(st.preset);
    if (P.g) { const d = A.decode(P.g, g); if (d) { g = d; st.edited = true; } }
    if (P.slip != null) g.slip = M.clamp(+P.slip, 0, 0.5);
    if (P.step != null) g.step = +P.step;
    if (P.gam != null) g.gamma = M.clamp(+P.gam, 0, 1);
    if (P.pit != null) g.pitReset = P.pit === 'reset';
    let mdp = A.build(g);
    // dynamic programming state
    let V = new Float64Array(mdp.n), prevV = null, k = 0, dpHist = [], acts = null, piState = null, peExact = null, lastKind = null, piCur = null;
    // learning state
    let LA = null, LB = null;
    const isDP = () => DP.includes(st.method);

    /* ---------- layout ---------- */
    const L = PG.layout(body);
    if (!document.getElementById('rl-style')) {
      const s = document.createElement('style'); s.id = 'rl-style';
      s.textContent = '.pg-stage.rl-stage{grid-template-columns:minmax(0,1fr);grid-template-rows:minmax(0,1fr) 8.6em}.pg-stage.rl-stage.rl-two{grid-template-columns:minmax(0,1fr) minmax(0,1fr)}.pg-stage.rl-stage .rl-curve{grid-column:1/-1}.rl-opts,.rl-run{display:flex;flex-direction:column;gap:.55em}.rl-opts:empty{display:none}'
        + '.rl-q{font:700 1em var(--mono)}.rl-star{color:var(--p-purple);font-weight:700}.rl-sw{display:inline-block;width:.8em;height:.8em;border-radius:2px;background:var(--c);vertical-align:-.1em;margin-right:.3em}.rl-diff{border-left:3px solid var(--p-purple);padding:.1em 0 .1em .6em;margin:.4em 0}'
        + '@media (max-width:760px){.pg-stage.rl-stage{grid-template-rows:none}.pg-stage.rl-stage.rl-two{grid-template-columns:minmax(0,1fr)}.pg-stage.rl-stage .pg-cv.rl-curve{min-height:9em}}';
      document.head.appendChild(s);
    }
    L.stage.classList.add('rl-stage');

    const gWorld = PG.ui.group(L.rail, 'World');
    const selPreset = PG.ui.select(gWorld, { label: 'Start from', value: st.preset, options: Object.entries(A.PRESETS).map(([key, p]) => [key, p.name]), onChange: v => { st.preset = v; st.edited = false; g = A.fromPreset(v); syncWorldControls(); rebuild(true); } });
    const presetNote = PG.ui.note(gWorld, '');
    PG.ui.seg(gWorld, { label: 'Clicking the grid', value: 'inspect', options: [['inspect', 'Inspect', 'Hover or click to explain'], ['wall', 'Wall', 'Paint or erase walls (drag)'], ['pit', 'Pit', 'Paint or erase pits (drag)'], ['goal', 'Goal', 'Paint or erase goals (drag)'], ['start', 'Start', 'Move the start cell'], ['wind', 'Wind', 'Click a column to cycle its wind 0, 1, 2'], ['arrow', 'Arrow', 'Policy evaluation with your arrows: click a cell to turn its arrow']], onChange: v => { st.tool = v; cvs.forEach(o => (o.c.el.style.cursor = v === 'inspect' ? 'default' : 'crosshair')); } });
    const sGoal = PG.ui.slider(gWorld, { label: 'Reward of a goal', min: 0, max: GOALS.length - 1, step: 1, value: 2, map: i => GOALS[i], unmap: v => near(GOALS, v), fmt: v => (v > 0 ? '+' : '') + v, onChange: v => { setRewards(3, v); } });
    const sPit = PG.ui.slider(gWorld, { label: 'Reward of a pit', min: 0, max: PITS.length - 1, step: 1, value: 6, map: i => PITS[i], unmap: v => near(PITS, v), fmt: v => String(v), onChange: v => { setRewards(2, v); } });

    const gDyn = PG.ui.group(L.rail, 'Dynamics and rewards');
    const sSlip = PG.ui.slider(gDyn, { label: 'Slip (moves go sideways)', min: 0, max: 0.5, step: 0.05, value: g.slip, fmt: v => v.toFixed(2), onChange: v => { g.slip = v; rebuild(); } });
    const sStep = PG.ui.slider(gDyn, { label: 'Reward per step', min: -1, max: 0.2, step: 0.01, value: g.step, fmt: v => v.toFixed(2), onChange: v => { g.step = v; rebuild(); } });
    const sGam = PG.ui.slider(gDyn, { label: 'Discount γ', min: 0.5, max: 1, step: 0.01, value: g.gamma, fmt: v => v.toFixed(2), onChange: v => { g.gamma = v; rebuild(); } });
    const segPit = PG.ui.seg(gDyn, { label: 'A pit', value: g.pitReset ? 'reset' : 'end', options: [['end', 'Ends the episode'], ['reset', 'Sends you to the start']], onChange: v => { g.pitReset = v === 'reset'; rebuild(); } });

    const gMeth = PG.ui.group(L.rail, 'Method');
    PG.ui.select(gMeth, { label: 'Algorithm', value: st.method, options: [['pe', 'Policy evaluation (DP)'], ['vi', 'Value iteration (DP)'], ['pi', 'Policy iteration (DP)'], ['mc', 'Monte Carlo control'], ['sarsa', 'SARSA'], ['esarsa', 'Expected SARSA'], ['q', 'Q-learning'], ['dyna', 'Dyna-Q']], onChange: v => { const fam = isDP(); st.method = v; methodControls(); if (fam !== isDP()) makeRunner(); buildStage(); resetRun(); insp.pin(null); } });
    const gOpts = PG.el(gMeth, 'div', 'rl-opts');
    const runBox = PG.el(gMeth, 'div', 'rl-run');
    const met = PG.ui.metrics(L.rail, ['', '', '']);
    const metNote = PG.ui.note(L.rail, '');
    const gShow = PG.ui.group(L.rail, 'Show');
    const segView = PG.ui.seg(gShow, { value: st.view, options: [['v', 'V(s) + arrows', 'State values and the greedy policy'], ['q', 'Q(s,a)', 'Four triangles per cell, one per action'], ['n', 'Visits', 'How often the agent entered each cell']], onChange: v => { st.view = v; insp.pin(null); save(); draw(); } });
    PG.ui.check(gShow, { label: 'Numbers in the cells', value: st.nums, onChange: v => { st.nums = v; save(); draw(); } });
    PG.ui.check(gShow, { label: 'Greedy path from the start', value: st.path, onChange: v => { st.path = v; save(); draw(); } });
    PG.ui.legend(gShow, [['var(--p-teal)', 'positive value', 1], ['var(--p-rose)', 'negative value', 1], ['var(--p-gold)', 'agent'], ['var(--p-purple)', 'greedy path', 'l']]);

    function syncWorldControls() {
      sSlip.set(g.slip, true); sStep.set(g.step, true); sGam.set(g.gamma, true); segPit.set(g.pitReset ? 'reset' : 'end', true);
      const gr = g.t.map((t, s) => (t === 3 ? g.r[s] : null)).filter(v => v != null), pr = g.t.map((t, s) => (t === 2 ? g.r[s] : null)).filter(v => v != null);
      if (gr.length) sGoal.set(gr[0], true); if (pr.length) sPit.set(pr[0], true);
      presetNote.textContent = st.edited ? 'Edited world. ' + (A.PRESETS[st.preset] ? 'Choose a preset again to restore it.' : '') : A.PRESETS[st.preset].note;
    }
    function setRewards(type, v) { g.t.forEach((t, s) => { if (t === type) g.r[s] = v; }); st.edited = true; rebuild(); }

    // method settings: rebuilt when the method changes (fixed rail order, scrolls inside)
    let sliders = {};
    function methodControls() {
      gOpts.innerHTML = ''; sliders = {};
      const m = st.method;
      if (m === 'pe') {
        PG.ui.seg(gOpts, { label: 'Policy to evaluate', value: st.pe, options: [['random', 'Uniform random'], ['custom', 'Your arrows']], onChange: v => { st.pe = v; if (v === 'custom' && !acts) optimalArrows(); resetRun(); } });
        PG.ui.buttons(gOpts, [{ label: 'Arrows ← an optimal policy', title: 'Set your arrows to a greedy policy of value iteration', onClick: () => { optimalArrows(); st.pe = 'custom'; methodControls(); resetRun(); } }]);
        PG.ui.note(gOpts, 'With "Your arrows", choose the Arrow tool and click cells to turn their arrows; the values re-converge.');
      }
      if (m === 'pi') PG.ui.seg(gOpts, { label: 'Evaluation step', value: st.pie, options: [['sweeps', 'Sweeps until stable'], ['exact', 'Exact linear solve']], onChange: v => { st.pie = v; resetRun(); } });
      if (LEARN.includes(m)) {
        if (m !== 'mc') sliders.alpha = PG.ui.slider(gOpts, { label: 'Step size α', min: 0.01, max: 1, step: 0.01, value: st.alpha, fmt: v => v.toFixed(2), onInput: v => { st.alpha = v; [LA, LB].forEach(l => l && (l.o.alpha = v)); save(); } });
        else PG.ui.note(gOpts, 'Monte Carlo averages returns: its step size is 1 / N(s, a).');
        sliders.eps = PG.ui.slider(gOpts, { label: 'Exploration ε', min: 0, max: 1, step: 0.01, value: st.eps, fmt: v => v.toFixed(2), onInput: v => { st.eps = v; [LA, LB].forEach(l => l && (l.o.eps = v)); save(); } });
        sliders.decay = PG.ui.slider(gOpts, { label: 'ε decay per episode', min: 0.95, max: 1, step: 0.001, value: st.decay, fmt: v => v.toFixed(3), onInput: v => { st.decay = v; [LA, LB].forEach(l => l && (l.o.decay = v)); save(); } });
        if (m === 'dyna' || st.cmp === 'dyna') sliders.n = PG.ui.slider(gOpts, { label: 'Planning steps n (Dyna-Q)', min: 0, max: 50, step: 1, value: st.n, onInput: v => { st.n = v; [LA, LB].forEach(l => l && (l.o.n = v)); save(); } });
        sliders.cap = PG.ui.slider(gOpts, { label: 'Step cap per episode', min: 50, max: 2000, step: 50, value: st.cap, onInput: v => { st.cap = v; [LA, LB].forEach(l => l && (l.o.maxSteps = v)); save(); } });
        PG.ui.select(gOpts, { label: 'Compare with (same world, same seed)', value: st.cmp, options: [['', 'No second learner']].concat(LEARN.filter(x => x !== m).map(x => [x, NAMES[x]])), onChange: v => { st.cmp = v; methodControls(); buildStage(); resetRun(); insp.pin(null); } });
        PG.ui.buttons(gOpts, [{ label: '+1 episode', onClick: () => { runner.stop(); runEpisodes(1); } }, { label: '+100', title: 'Run 100 episodes', onClick: () => { runner.stop(); runEpisodes(100); } }, { label: 'New seed', title: 'Restart with another random seed', onClick: () => { st.seed++; resetRun(); } }]);
      }
      if (st.cmp && !LEARN.includes(m)) st.cmp = '';
    }

    /* ---------- runner ---------- */
    let runner = null;
    function makeRunner() {
      if (runner) runner.stop();
      runBox.innerHTML = '';
      runner = PG.runner(runBox, isDP()
        ? { step: dpStep, reset: resetRun, draw: frame, toEnd: dpToEnd, visible: () => cvs.length && cvs[0].c.visible(), speeds: [['Slow', 0.06], ['Normal', 0.25], ['Fast', 2], ['Max', 40]], speed: 1, stepLabel: 'Sweep' }
        : { step: learnStep, reset: resetRun, draw: frame, toEnd: () => runEpisodes(200, true), visible: () => cvs.length && cvs[0].c.visible(), speeds: [['Slow', 0.1], ['Walk', 1], ['Fast', 250], ['Max', 4000]], speed: 1, stepLabel: 'Step' });
    }

    /* ---------- run state ---------- */
    function learnerOpts() { return { alpha: st.alpha, eps: st.eps, decay: st.decay, epsMin: 0, n: st.n, maxSteps: st.cap }; }
    function currentPi() { return piCur || (piCur = st.pe === 'custom' && acts ? A.detPolicy(mdp, acts) : A.randomPolicy(mdp)); }
    function optimalArrows() { const r = A.solveVI(mdp, 1e-10, 20000); acts = new Array(mdp.n).fill(0); for (const s of mdp.S) acts[s] = A.bestSet(A.qRow(mdp, r.V, s))[0]; }
    function resetRun(keepV) {
      if (runner) runner.stop();
      prevV = null; k = 0; dpHist = []; peExact = null; lastKind = null; piCur = null;
      if (!keepV) V = new Float64Array(mdp.n);
      else { const V2 = new Float64Array(mdp.n); for (const s of mdp.S) V2[s] = isFinite(V[s]) ? V[s] : 0; V = V2; }
      piState = st.method === 'pi' ? A.policyIteration(mdp, { exact: st.pie === 'exact' }) : null;
      if (st.method === 'pe') { try { peExact = A.evalExact(mdp, currentPi()); } catch (e) { peExact = null; } }
      LA = LB = null;
      if (LEARN.includes(st.method)) { LA = A.learner(mdp, st.method, learnerOpts(), st.seed); if (st.cmp) LB = A.learner(mdp, st.cmp, learnerOpts(), st.seed); }
      save(); frame(true);
    }
    function rebuild(fresh) {
      A.fixStart(g); mdp = A.build(g); piCur = null;
      if (acts && acts.length !== mdp.n) acts = null;
      if (st.pe === 'custom' && !acts) optimalArrows();
      const s = insp.pinned, stale = fresh || (s && s.s != null && (s.s >= mdp.n || !mdp.active[s.s]));
      syncWorldControls(); resetRun(!fresh && isDP() && st.method !== 'pi');
      if (stale) insp.pin(null);   // after the reset, so no redraw meets old tables with the new grid
    }
    function dpStep() {
      if (st.method === 'pi') {
        if (piState.done) return false;
        const ph = piState.phase; prevV = piState.V; const more = piState.step(); V = piState.V; k = piState.totalSweeps;
        if (ph === 'eval') { lastKind = piState.exact ? 'exact' : 'eval'; if (piState.exact) prevV = V; else dpHist.push({ d: piState.delta }); }
        else { lastKind = 'improve'; prevV = V; dpHist.push({ imp: true, changed: piState.changed.length }); }
        return more;
      }
      const r = st.method === 'vi' ? A.viSweep(mdp, V) : A.evalSweep(mdp, V, currentPi());
      prevV = V; V = r.V; k++; dpHist.push({ d: r.delta });
      return r.delta > 1e-10 && k < 100000;
    }
    function dpToEnd() { let i = 0; while (dpStep() && i++ < 100000); }
    function learnStep() { if (!LA.ok()) return false; LA.step(); if (LB) LB.step(); return true; }
    function runEpisodes(nEp, quiet) {
      if (!LA.ok()) { if (!quiet) frame(true); return; }
      // each learner runs its own n episodes (in lockstep play they share steps, so their episode counts drift apart)
      for (const l of [LA, LB]) { if (!l) continue; const target = l.ep + nEp; let guard = 0; while (l.ep < target && guard++ < 5e6) l.step(); }
      if (!quiet) frame(true);
    }

    /* ---------- stage ---------- */
    let cvs = [], curve = null;
    function buildStage() {
      L.stage.innerHTML = ''; cvs = [];
      const two = !!(LEARN.includes(st.method) && st.cmp);
      L.stage.classList.toggle('rl-two', two);
      (two ? ['A', 'B'] : ['A']).forEach(slot => { const c = PG.canvas(L.stage, { label: 'The grid world: values, policy arrows and the agent', drag: true }); cvs.push({ c, slot }); attach(cvs[cvs.length - 1]); });
      curve = PG.canvas(L.stage, { cls: 'rl-curve', label: 'Learning curve or convergence plot' });
      attachCurve();
    }
    const learnerOf = slot => (slot === 'B' ? LB : LA);
    const methodOf = slot => (slot === 'B' ? st.cmp : st.method);

    /* ---------- geometry ---------- */
    function geo(f) {
      const wind = g.wind.some(v => v) ? 16 : 0, top = cvs.length > 1 ? 20 : 4, pad = 6;
      const cs = Math.max(6, Math.floor(Math.min((f.w - 2 * pad) / g.W, (f.h - pad - top - wind) / g.H)));
      return { cs, ox: Math.floor((f.w - cs * g.W) / 2), oy: Math.floor(top + (f.h - top - wind - pad - cs * g.H) / 2), wind };
    }
    const cxy = (G, s) => [G.ox + (s % g.W) * G.cs + G.cs / 2, G.oy + Math.floor(s / g.W) * G.cs + G.cs / 2];
    function hit(G, p) {
      const x = Math.floor((p.x - G.ox) / G.cs), y = Math.floor((p.y - G.oy) / G.cs);
      if (x < 0 || y < 0 || x >= g.W || y >= g.H) return null;
      const s = y * g.W + x, [cx, cy] = cxy(G, s), dx = p.x - cx, dy = p.y - cy;
      return { s, x, a: Math.abs(dx) > Math.abs(dy) ? (dx > 0 ? 1 : 3) : (dy > 0 ? 2 : 0) };
    }

    /* ---------- values the picture shows ---------- */
    function valuesOf(slot) { if (isDP()) return V; const l = learnerOf(slot); return l && l.Q.length === mdp.n * 4 ? l.V() : new Float64Array(mdp.n); }
    function qOf(slot, s) { if (isDP()) return mdp.out[s] ? A.qRow(mdp, V, s) : [0, 0, 0, 0]; const l = learnerOf(slot); return l && l.Q.length === mdp.n * 4 ? l.qs(s) : [0, 0, 0, 0]; }
    function policyOf(slot, s) {   // the arrows drawn: π for evaluation and policy iteration, greedy otherwise
      if (st.method === 'pe') return currentPi()[s];
      if (st.method === 'pi') return piState ? piState.pi[s] : null;
      const q = qOf(slot, s), B = A.bestSet(q); if (!isDP() && q.every(v => v === q[0])) return [0, 0, 0, 0];
      return [0, 1, 2, 3].map(a => (B.includes(a) ? 1 / B.length : 0));
    }
    function cellName(s) { return `(${(s % g.W) + 1}, ${Math.floor(s / g.W) + 1})`; }

    /* ---------- drawing ---------- */
    function heat(v, vmax, C) { if (!isFinite(v) || Math.abs(v) < 1e-12) return C.surface; return PG.mix(C.surface, v > 0 ? C.teal : C.rose, 0.12 + 0.78 * Math.min(1, Math.abs(v) / vmax)); }
    const fmtV = (v, cs) => { const a = Math.abs(v); return a >= 100 ? v.toFixed(0) : a >= 10 || cs < 40 ? v.toFixed(1) : v.toFixed(2); };
    function drawGrid(o) {
      const c = o.c; if (!c.visible()) return;
      const f = c.fit(), ctx = f.ctx, C = PG.col(), G = geo(f), cs = G.cs, slot = o.slot;
      ctx.fillStyle = C.surface; ctx.fillRect(0, 0, f.w, f.h);
      const l0 = isDP() ? null : learnerOf(slot), l = l0 && l0.Q.length === mdp.n * 4 ? l0 : null, Vd = l || isDP() ? valuesOf(slot) : new Float64Array(mdp.n);
      if (Vd.length !== mdp.n) return;
      let vmax = 1e-9; for (const s of mdp.S) vmax = Math.max(vmax, Math.abs(Vd[s]));
      if (st.view === 'q') for (const s of mdp.S) for (const q of qOf(slot, s)) vmax = Math.max(vmax, Math.abs(q));
      let nmax = 1; if (l) for (let s = 0; s < mdp.n; s++) nmax = Math.max(nmax, l.visits[s]);
      const sel = insp.active(), selS = sel && sel.s != null && (sel.slot || 'A') === slot ? sel.s : -1;
      const fs = Math.max(8, Math.min(13, cs * 0.26));
      for (let s = 0; s < mdp.n; s++) {
        const x0 = G.ox + (s % g.W) * cs, y0 = G.oy + Math.floor(s / g.W) * cs, t = g.t[s];
        if (t === A.WALL) { ctx.fillStyle = C.dark ? PG.mix(C.slate, C.surface, 0.3) : PG.mix(C.slate, C.ink, 0.25); ctx.fillRect(x0, y0, cs, cs); ctx.strokeStyle = PG.rgba(C.surface, 0.18); ctx.lineWidth = 1; ctx.beginPath(); for (let q = 0.25; q < 2; q += 0.5) { ctx.moveTo(x0 + Math.max(0, q - 1) * cs, y0 + Math.min(1, q) * cs); ctx.lineTo(x0 + Math.min(1, q) * cs, y0 + Math.max(0, q - 1) * cs); } ctx.stroke(); continue; }
        if (t === A.PIT || t === A.GOAL) {
          const col = t === A.GOAL ? (g.r[s] >= 0 ? C.green : C.slate) : C.rose;
          ctx.fillStyle = PG.mix(C.surface, col, 0.85); ctx.fillRect(x0, y0, cs, cs);
          if (t === A.PIT) { ctx.beginPath(); ctx.ellipse(x0 + cs / 2, y0 + cs * 0.62, cs * 0.3, cs * 0.12, 0, 0, 7); ctx.fillStyle = PG.rgba(C.ink, 0.35); ctx.fill(); }
          else { ctx.strokeStyle = PG.rgba(C.surface, 0.9); ctx.lineWidth = Math.max(1.5, cs * 0.05); ctx.beginPath(); ctx.moveTo(x0 + cs * 0.2, y0 + cs * 0.62); ctx.lineTo(x0 + cs * 0.2, y0 + cs * 0.14); ctx.lineTo(x0 + cs * 0.44, y0 + cs * 0.23); ctx.lineTo(x0 + cs * 0.2, y0 + cs * 0.32); ctx.stroke(); }
          if (cs >= 18) PG.text(ctx, (g.r[s] > 0 ? '+' : '') + (+g.r[s].toFixed(2)), x0 + cs * (t === A.GOAL ? 0.62 : 0.5), y0 + cs * (t === A.GOAL ? 0.66 : 0.5), { C, bold: true, size: Math.max(9, Math.min(14, cs * 0.3)), align: 'center', color: C.ink, halo: true });
          continue;
        }
        if (!mdp.active[s]) continue;
        if (st.view === 'q' && !mdp.term[s]) {
          const q = qOf(slot, s), cx = x0 + cs / 2, cy = y0 + cs / 2, cor = [[x0, y0], [x0 + cs, y0], [x0 + cs, y0 + cs], [x0, y0 + cs]];
          for (let a = 0; a < 4; a++) {
            const p1 = cor[a], p2 = cor[(a + 1) % 4];
            ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(p1[0], p1[1]); ctx.lineTo(p2[0], p2[1]); ctx.closePath();
            ctx.fillStyle = heat(q[a], vmax, C); ctx.fill(); ctx.strokeStyle = PG.rgba(C.line, 0.9); ctx.lineWidth = 0.7; ctx.stroke();
            if (st.nums && cs >= 52) { const tx = cx + [0, 1, 0, -1][a] * cs * 0.3, ty = cy + [-1, 0, 1, 0][a] * cs * 0.32; PG.text(ctx, fmtV(q[a], cs), tx, ty, { C, size: Math.max(8, cs * 0.14), align: 'center', color: C.ink }); }
          }
          if (sel && sel.kind === 'tri' && sel.s === s && (sel.slot || 'A') === slot) { const a = sel.a, p1 = cor[a], p2 = cor[(a + 1) % 4]; ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(p1[0], p1[1]); ctx.lineTo(p2[0], p2[1]); ctx.closePath(); ctx.strokeStyle = C.purple; ctx.lineWidth = 2.5; ctx.stroke(); }
        } else if (st.view === 'n' && l) {
          const n = l.visits[s]; ctx.fillStyle = n ? PG.mix(C.surface, C.blue, 0.1 + 0.8 * Math.log(1 + n) / Math.log(1 + nmax)) : C.surface; ctx.fillRect(x0, y0, cs, cs);
          if (st.nums && cs >= 26) PG.text(ctx, String(n), x0 + cs / 2, y0 + cs / 2, { C, size: fs, align: 'center', color: C.ink });
        } else {
          ctx.fillStyle = heat(Vd[s], vmax, C); ctx.fillRect(x0, y0, cs, cs);
          if (!mdp.term[s]) {
            const pi = policyOf(slot, s);
            if (pi) for (let a = 0; a < 4; a++) if (pi[a] > 1e-9) { const cx = x0 + cs / 2, cy = y0 + cs / 2, len = cs * (0.14 + 0.22 * Math.sqrt(pi[a])); PG.arrow(ctx, cx, cy, cx + [0, 1, 0, -1][a] * len, cy + [-1, 0, 1, 0][a] * len, { color: PG.rgba(C.ink, 0.72), lw: Math.max(1, cs * 0.035), head: Math.max(4, cs * 0.11) }); }
            if (st.nums && cs >= 30) PG.text(ctx, fmtV(Vd[s], cs), x0 + 3, y0 + fs * 0.75, { C, size: fs * 0.88, color: C.ink, halo: true });
          }
        }
        if (piState && piState.changed && piState.changed.includes(s) && st.view !== 'n') { ctx.beginPath(); ctx.arc(x0 + cs - 6, y0 + 6, 3.5, 0, 7); ctx.fillStyle = C.purple; ctx.fill(); }
      }
      // wind: a faint upward chevron in each windy column, and its strength under the grid
      g.wind.forEach((w, x) => {
        if (!w) return;
        ctx.fillStyle = PG.rgba(C.blue, 0.08 * w); ctx.fillRect(G.ox + x * cs, G.oy, cs, cs * g.H);
        PG.text(ctx, '↑'.repeat(w), G.ox + x * cs + cs / 2, G.oy + cs * g.H + 9, { C, bold: true, size: 11, align: 'center', color: C.blue });
      });
      // grid lines and start
      ctx.strokeStyle = C.line; ctx.lineWidth = 1;
      ctx.beginPath(); for (let x = 0; x <= g.W; x++) { ctx.moveTo(G.ox + x * cs + 0.5, G.oy); ctx.lineTo(G.ox + x * cs + 0.5, G.oy + g.H * cs); } for (let y = 0; y <= g.H; y++) { ctx.moveTo(G.ox, G.oy + y * cs + 0.5); ctx.lineTo(G.ox + g.W * cs, G.oy + y * cs + 0.5); } ctx.stroke();
      if (g.start >= 0) { const [sx, sy] = cxy(G, g.start); ctx.beginPath(); ctx.arc(sx, sy, cs * 0.36, 0, 7); ctx.strokeStyle = C.blue; ctx.lineWidth = Math.max(1.5, cs * 0.06); ctx.stroke(); if (cs >= 22 && !(st.nums && st.view === 'q' && cs >= 52)) PG.text(ctx, 'S', sx, sy + cs * 0.22, { C, bold: true, size: Math.max(8, cs * 0.2), align: 'center', color: C.blue, halo: true }); }
      // DP: the successor cells of the inspected cell's best action
      if (isDP() && selS >= 0 && mdp.out[selS]) {
        const src = sel.kind === 'tri' ? V : prevV || V, b = A.backup(mdp, src, selS), a = sel.kind === 'tri' ? sel.a : M.argmax(b.map(x => x.q)), [x1, y1] = cxy(G, selS);
        b[a].terms.forEach(tm => { const [x2, y2] = cxy(G, tm.fell !== false ? tm.fell : tm.s2); ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.strokeStyle = PG.rgba(C.purple, 0.4 + 0.6 * tm.p); ctx.lineWidth = 1 + 3 * tm.p; ctx.setLineDash([4, 3]); ctx.stroke(); ctx.setLineDash([]); ctx.beginPath(); ctx.arc(x2, y2, 3 + 3 * tm.p, 0, 7); ctx.fillStyle = C.purple; ctx.fill(); });
      }
      // the greedy path from the start
      if (st.path && st.view !== 'n' && g.start >= 0) {
        const path = A.greedyPath(mdp, s => qOf(slot, s), g.start, g.W * g.H * 2);
        if (path.length > 1 && (isDP() || (l && l.updates))) {
          ctx.beginPath(); path.forEach((s, i) => { const [x, y] = cxy(G, s); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
          ctx.strokeStyle = PG.rgba(C.purple, 0.85); ctx.lineWidth = Math.max(2, Math.min(4.5, cs * 0.06)); ctx.setLineDash([Math.min(12, cs * 0.18), Math.min(7, cs * 0.12)]); ctx.stroke(); ctx.setLineDash([]);
        }
      }
      // the agent and the trail of its current episode
      if (l && l.s >= 0) {
        const tr = l.trail.slice(-60);
        ctx.beginPath(); tr.forEach((s, i) => { const [x, y] = cxy(G, s); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }); ctx.strokeStyle = PG.rgba(C.gold, 0.6); ctx.lineWidth = Math.max(1.5, cs * 0.05); ctx.stroke();
        const [ax, ay] = cxy(G, l.s); ctx.beginPath(); ctx.arc(ax, ay, cs * 0.24, 0, 7); ctx.fillStyle = C.gold; ctx.fill(); ctx.strokeStyle = C.ink; ctx.lineWidth = sel && sel.kind === 'agent' && sel.slot === slot ? 2.8 : 1.4; ctx.stroke();
      }
      if (selS >= 0 && sel.kind !== 'tri') { const x0 = G.ox + (selS % g.W) * cs, y0 = G.oy + Math.floor(selS / g.W) * cs; ctx.strokeStyle = C.ink; ctx.lineWidth = 2.5; ctx.strokeRect(x0 + 1.5, y0 + 1.5, cs - 3, cs - 3); }
      if (cvs.length > 1) PG.text(ctx, `${slot} · ${NAMES[methodOf(slot)]}${l ? ` · episode ${l.ep}` : ''}`, 8, 11, { C, bold: true, size: 12.5, color: slot === 'A' ? C.blue : C.orange });
      if (st.view === 'n' && !l) PG.text(ctx, 'Visit counts come from a learning agent: choose a learning method.', f.w / 2, G.oy + 14, { C, align: 'center', size: 12.5, halo: true, color: C.ink2 });
      o.G = G;
    }
    // learning curve (return per episode) or, for dynamic programming, the convergence plot max |ΔV| per sweep
    function drawCurve() {
      if (!curve || !curve.visible()) return;
      const f = curve.fit(), ctx = f.ctx, C = PG.col(), padL = 46, padR = 10, padT = 18, padB = 18, w = f.w - padL - padR, h = f.h - padT - padB;
      ctx.fillStyle = C.surface; ctx.fillRect(0, 0, f.w, f.h);
      ctx.strokeStyle = C.line; ctx.lineWidth = 1; ctx.strokeRect(padL, padT, w, h);
      if (isDP()) {
        const ds = dpHist.map(o => o.d).filter(d => d > 0 && isFinite(d));
        if (st.method === 'pi' && piState.exact) {
          const im = dpHist.filter(o => o.imp);
          PG.text(ctx, 'Policy iteration with exact evaluation: cells whose action changed at each improvement', padL, 9, { C, size: 11, color: C.ink2 });
          if (!im.length) { PG.text(ctx, 'Press Sweep or Play: each press evaluates exactly or improves once.', padL + w / 2, padT + h / 2, { C, align: 'center', size: 12, color: C.ink2 }); return; }
          const mx = Math.max(1, ...im.map(o => o.changed)), bw = Math.min(60, w / Math.max(4, im.length));
          im.forEach((o, i) => { const hh = h * o.changed / mx; ctx.fillStyle = C.purple; ctx.fillRect(padL + 8 + i * bw, padT + h - hh, bw * 0.7, hh); PG.text(ctx, String(o.changed), padL + 8 + i * bw + bw * 0.35, padT + h - hh - 7, { C, size: 10, align: 'center', color: C.ink2 }); });
          return;
        }
        PG.text(ctx, st.method === 'pi' ? 'Largest change max |ΔV| per evaluation sweep (log scale); purple lines: policy improvements' : 'Largest change max |ΔV| per sweep (log scale)', padL, 9, { C, size: 11, color: C.ink2 });
        if (!ds.length) { PG.text(ctx, 'Press Sweep or Play.', padL + w / 2, padT + h / 2, { C, align: 'center', size: 12, color: C.ink2 }); return; }
        const lo = Math.floor(Math.log10(Math.min(...ds))), hi = Math.ceil(Math.log10(Math.max(...ds))) + (Math.min(...ds) === Math.max(...ds) ? 1 : 0), n = Math.max(2, dpHist.length);
        const X = i => padL + w * i / (n - 1), Y = d => padT + h * (1 - (Math.log10(d) - lo) / Math.max(1e-9, hi - lo));
        PG.text(ctx, `1e${hi}`, padL - 4, padT + 4, { C, size: 10, align: 'right', color: C.ink2, mono: true }); PG.text(ctx, `1e${lo}`, padL - 4, padT + h - 4, { C, size: 10, align: 'right', color: C.ink2, mono: true });
        dpHist.forEach((o, i) => { if (o.imp) { ctx.strokeStyle = PG.rgba(C.purple, 0.7); ctx.beginPath(); ctx.moveTo(X(i), padT); ctx.lineTo(X(i), padT + h); ctx.stroke(); } });
        ctx.beginPath(); let started = false;
        dpHist.forEach((o, i) => { if (!(o.d > 0)) return; const x = X(i), y = Y(o.d); started ? ctx.lineTo(x, y) : ctx.moveTo(x, y); started = true; });
        ctx.strokeStyle = C.blue; ctx.lineWidth = 2; ctx.stroke();
        PG.text(ctx, `sweep ${k}`, padL + w, padT + h + 10, { C, size: 10, align: 'right', color: C.ink2 });
        return;
      }
      const sets = [[LA, C.blue], [LB, C.orange]].filter(([l]) => l && l.returns.length);
      PG.text(ctx, 'Sum of rewards per episode (undiscounted); thin: each episode, thick: average of the last 10' + (sets.length > 1 ? ' · blue A, orange B' : ''), padL, 9, { C, size: 11, color: C.ink2 });
      if (!sets.length) { PG.text(ctx, 'Run some episodes to see the learning curve.', padL + w / 2, padT + h / 2, { C, align: 'center', size: 12, color: C.ink2 }); return; }
      const all = sets.flatMap(([l]) => l.returns), sorted = all.slice().sort((a, b) => a - b);
      let lo = sorted[Math.floor(0.04 * (sorted.length - 1))], hi = sorted[sorted.length - 1];
      if (hi - lo < 1e-9) { lo -= 1; hi += 1; }
      const n = Math.max(2, ...sets.map(([l]) => l.returns.length)), X = i => padL + w * i / (n - 1), Y = v => padT + h * (1 - (M.clamp(v, lo, hi) - lo) / (hi - lo));
      PG.text(ctx, F(hi, 1), padL - 4, padT + 5, { C, size: 10, align: 'right', color: C.ink2, mono: true }); PG.text(ctx, F(lo, 1), padL - 4, padT + h - 5, { C, size: 10, align: 'right', color: C.ink2, mono: true });
      if (lo < 0 && hi > 0) { ctx.strokeStyle = C.line; ctx.beginPath(); ctx.moveTo(padL, Y(0)); ctx.lineTo(padL + w, Y(0)); ctx.stroke(); }
      for (const [l, col] of sets) {
        const R = l.returns, step = Math.max(1, Math.floor(R.length / 600));
        ctx.beginPath(); for (let i = 0; i < R.length; i += step) { i ? ctx.lineTo(X(i), Y(R[i])) : ctx.moveTo(X(i), Y(R[i])); } ctx.strokeStyle = PG.rgba(col, 0.3); ctx.lineWidth = 1; ctx.stroke();
        ctx.beginPath(); let s = 0; for (let i = 0; i < R.length; i++) { s += R[i]; if (i >= 10) s -= R[i - 10]; const m = s / Math.min(10, i + 1); if (i % step === 0 || i === R.length - 1) { i ? ctx.lineTo(X(i), Y(m)) : ctx.moveTo(X(i), Y(m)); } } ctx.strokeStyle = col; ctx.lineWidth = 2.2; ctx.stroke();
      }
      const sel = insp.active();
      if (sel && sel.kind === 'ep') { ctx.strokeStyle = C.purple; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(X(sel.id), padT); ctx.lineTo(X(sel.id), padT + h); ctx.stroke(); }
      PG.text(ctx, `episode ${n - 1}`, padL + w, padT + h + 10, { C, size: 10, align: 'right', color: C.ink2 });
      curve.X = X; curve.n = n; curve.padL = padL; curve.w = w;
    }
    function draw() { cvs.forEach(drawGrid); drawCurve(); }
    let lastRefresh = 0;
    function frame(force) {
      draw(); metrics();
      const now = performance.now();
      if (force === true || !runner || !runner.playing() || now - lastRefresh > 350) { lastRefresh = now; insp.refresh(); }
    }
    function metrics() {
      if (isDP()) {
        const last = dpHist.length ? dpHist[dpHist.length - 1].d : NaN;
        metLabels(['Sweeps', 'max |ΔV|', 'V(start)']);
        met.set(String(k), dpHist.length ? F(last, 2) : '–', F(V[g.start], 3));
        let note = '';
        if (st.method === 'pi') note = piState.error ? piState.error : `Policy iteration: round ${piState.iter + 1}, ${piState.done ? 'done: the policy is stable, so it is optimal' : piState.phase === 'eval' ? 'evaluating the current policy' : 'next: improve the policy (act greedily)'}.${piState.changed.length && !piState.done ? ` The last improvement changed ${piState.changed.length} cells (purple dots).` : ''}`;
        else if (st.method === 'vi') note = dpHist.length && last <= 1e-10 ? `Converged after ${k} sweeps: V satisfies the Bellman optimality equation.` : 'Each sweep backs up every cell once from the previous values.';
        else note = (st.pe === 'custom' ? 'Evaluating your arrows. ' : 'Evaluating the uniform random policy. ') + (peExact ? `The exact value of the start is ${F(peExact[g.start], 3)}.` : 'This policy never ends from some cell, so with γ = 1 its values are infinite.');
        metNote.textContent = note; if (runner) runner.info(st.method === 'pi' ? (piState.done ? 'stable' : piState.phase) : '');
        return;
      }
      metLabels(['Episodes', 'Last return', 'Avg last 20']);
      const R = LA.returns, avg = R.length ? R.slice(-20).reduce((a, b) => a + b, 0) / Math.min(20, R.length) : NaN;
      met.set(String(LA.ep), R.length ? F(R[R.length - 1], 2) : '–', R.length ? F(avg, 2) : '–');
      let note = `${NAMES[st.method]}: ${LA.steps} steps, ε now ${F(LA.epsNow(), 3)}.`;
      const cut = LA.truncated.filter(x => x).length; if (cut) note += ` ${cut} episodes hit the step cap.`;
      if (LB) { const RB = LB.returns, ab = RB.length ? RB.slice(-20).reduce((a, b) => a + b, 0) / Math.min(20, RB.length) : NaN; note += ` B (${NAMES[st.cmp]}): average of the last 20 returns ${F(ab, 2)}.`; }
      metNote.textContent = note; if (runner) runner.info(LA.s >= 0 ? `ep ${LA.ep}, t ${LA.t}` : '');
    }
    function metLabels(ls) { met.el.querySelectorAll('.pg-mt span').forEach((sp, i) => (sp.textContent = ls[i])); }

    /* ---------- pointer ---------- */
    let stroke = null;
    function paintCell(s, x) {
      const tool = st.tool;
      if (tool === 'wind') { g.wind[x] = ((g.wind[x] || 0) + 1) % 3; return true; }
      if (tool === 'start') { if (g.t[s] !== A.EMPTY) return false; g.start = s; return true; }
      if (tool === 'arrow') { if (st.method !== 'pe' || st.pe !== 'custom' || !mdp.out[s]) return false; acts[s] = (acts[s] + 1) % 4; return true; }
      const type = { wall: A.WALL, pit: A.PIT, goal: A.GOAL }[tool];
      if (type == null) return false;
      if (stroke.mode == null) stroke.mode = g.t[s] === type ? 'erase' : 'paint';
      const want = stroke.mode === 'erase' ? (g.t[s] === type ? A.EMPTY : g.t[s]) : type;
      if (g.t[s] === want) return false;
      g.t[s] = want; g.r[s] = want === A.GOAL ? sGoal.get() : want === A.PIT ? sPit.get() : 0;
      return true;
    }
    function afterEdit() {
      if (st.tool === 'arrow') { peExact = null; piCur = null; prevV = null; try { peExact = A.evalExact(mdp, currentPi()); } catch (e) { peExact = null; } dpHist = []; k = 0; frame(true); save(); return; }
      st.edited = true; rebuild();
    }
    function attach(o) {
      const el = o.c.el;
      const toHit = p => (o.G ? hit(o.G, p) : null);
      const selAt = p => {
        const h = toHit(p); if (!h) return null;
        const l = learnerOf(o.slot);
        if (l && l.s >= 0) { const [ax, ay] = cxy(o.G, l.s); if (Math.hypot(p.x - ax, p.y - ay) < o.G.cs * 0.26) return { kind: 'agent', id: o.slot, slot: o.slot }; }
        if (st.view === 'q' && mdp.out[h.s]) return { kind: 'tri', id: o.slot + (h.s * 4 + h.a), s: h.s, a: h.a, slot: o.slot };
        return { kind: 'cell', id: o.slot + h.s, s: h.s, slot: o.slot };
      };
      PG.pointer(el, {
        down: p => {
          if (st.tool === 'inspect') return false;
          const h = toHit(p); if (!h) return false;
          runner.stop(); stroke = { mode: null, done: new Set([h.s]), changed: false, col: h.x };
          stroke.changed = paintCell(h.s, h.x);
          if (st.tool === 'wind' || st.tool === 'start' || st.tool === 'arrow') { if (stroke.changed) afterEdit(); stroke.changed = false; }
          else if (stroke.changed) { mdp = A.build(g); draw(); }
          return true;
        },
        drag: p => {
          if (!stroke || !['wall', 'pit', 'goal'].includes(st.tool)) return;
          const h = toHit(p); if (!h || stroke.done.has(h.s)) return;
          stroke.done.add(h.s); if (paintCell(h.s, h.x)) { stroke.changed = true; A.fixStart(g); mdp = A.build(g); draw(); }
        },
        up: () => { if (stroke && stroke.changed) afterEdit(); stroke = null; },
        click: p => { if (st.tool !== 'inspect') return; const s = selAt(p); insp.toggle(s); draw(); },
        hover: p => { if (st.tool !== 'inspect') return; insp.hover(selAt(p)); if (!insp.pinned) drawSoon(); },
        leave: () => { insp.hover(null); drawSoon(); }
      });
      el.addEventListener('keydown', e => {
        const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
        const cur = insp.pinned && insp.pinned.s != null ? insp.pinned.s : g.start;
        if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); insp.pin({ kind: 'cell', id: o.slot + g.start, s: g.start, slot: o.slot }); draw(); }
        else if (d) { e.preventDefault(); const x = M.clamp((cur % g.W) + d[0], 0, g.W - 1), y = M.clamp(Math.floor(cur / g.W) + d[1], 0, g.H - 1), s = y * g.W + x; insp.pin({ kind: 'cell', id: o.slot + s, s, slot: o.slot }); draw(); }
      });
    }
    function attachCurve() {
      const sel = p => { if (isDP() || !curve.X || !LA || !LA.returns.length) return null; const i = Math.round((p.x - curve.padL) / curve.w * (curve.n - 1)); if (i < 0 || i >= curve.n) return null; return { kind: 'ep', id: i }; };
      PG.pointer(curve.el, { click: p => { insp.toggle(sel(p)); draw(); }, hover: p => { insp.hover(sel(p)); if (!insp.pinned) drawSoon(); }, leave: () => { insp.hover(null); drawSoon(); } });
    }
    let dsoon = 0;
    const drawSoon = () => { cancelAnimationFrame(dsoon); dsoon = requestAnimationFrame(draw); };

    /* ---------- Inspector ---------- */
    const IDLE = {
      pe: { tex: ['V_{k+1}(s)=\\sum_a \\pi(a\\mid s)\\sum_{s\'} p(s\'\\mid s,a)\\,\\big[r+\\gamma V_k(s\')\\big]', '(I-\\gamma P_\\pi)\\,V_\\pi=r_\\pi'], body: '<p>Policy evaluation asks: if you follow the policy π forever, how much reward do you collect from each cell? Each sweep replaces every value by the average, over the policy\'s actions and the world\'s outcomes, of the reward plus the discounted value of where you land. The sweeps converge to the exact answer of a linear system.</p>' },
      vi: { tex: ['V_{k+1}(s)=\\max_a \\sum_{s\'} p(s\'\\mid s,a)\\,\\big[r+\\gamma V_k(s\')\\big]'], body: '<p>Value iteration does the same backup but takes the best action instead of the policy\'s average. Values spread outward from the rewards one cell per sweep. When nothing changes any more, V solves the Bellman optimality equation and the arrows (greedy actions) form an optimal policy.</p>' },
      pi: { tex: ['\\text{evaluate: } V_\\pi(s)=\\sum_a\\pi(a\\mid s)\\,Q_\\pi(s,a)', '\\text{improve: } \\pi\'(s)=\\arg\\max_a \\sum_{s\'}p(s\'\\mid s,a)\\big[r+\\gamma V_\\pi(s\')\\big]'], body: '<p>Policy iteration alternates two phases. It evaluates the current policy completely, then improves it by acting greedily with respect to those values. Each improvement can only help, and there are finitely many policies, so it stops after a few rounds with an optimal policy.</p>' },
      mc: { tex: ['G_t=r_{t+1}+\\gamma r_{t+2}+\\gamma^2 r_{t+3}+\\dots', 'Q(s,a)\\leftarrow Q(s,a)+\\tfrac{1}{N(s,a)}\\big[G_t-Q(s,a)\\big]'], body: '<p>Monte Carlo control plays a whole episode with an ε-greedy policy, then, for the first visit of each state-action pair, moves Q toward the return G that actually followed. It needs no model and does not bootstrap, but it learns only when an episode ends.</p>' },
      sarsa: { tex: ['Q(s,a)\\leftarrow Q(s,a)+\\alpha\\big[r+\\gamma Q(s\',a\')-Q(s,a)\\big]'], body: '<p>SARSA (state, action, reward, next state, next action) is temporal-difference (TD) learning on the policy you follow: the target uses the action a\' you will really take next, exploration included. On the cliff it learns the safe path, because it knows it sometimes stumbles.</p>' },
      esarsa: { tex: ['Q(s,a)\\leftarrow Q(s,a)+\\alpha\\Big[r+\\gamma\\sum_{a\'}\\pi(a\'\\mid s\')Q(s\',a\')-Q(s,a)\\Big]'], body: '<p>Expected SARSA replaces the sampled next action by the average over the ε-greedy policy. Same answer as SARSA on average, with less noise in each update.</p>' },
      q: { tex: ['Q(s,a)\\leftarrow Q(s,a)+\\alpha\\big[r+\\gamma \\max_{a\'}Q(s\',a\')-Q(s,a)\\big]'], body: '<p>Q-learning is off-policy temporal-difference (TD) learning: it explores with ε-greedy but its target assumes you act greedily afterwards. It learns the optimal values, so on the cliff it walks the edge (and falls in while exploring).</p>' },
      dyna: { tex: ['\\text{real step: Q-learning update, then } \\hat M(s,a)\\leftarrow(r,s\')', '\\text{n times: pick a seen }(s,a),\\ (r,s\')=\\hat M(s,a),\\ \\text{Q-learning update}'], body: '<p>Dyna-Q learns a model of the world from its own experience (the last outcome seen for each state and action) and replays it: n extra planning updates per real step. With n = 0 it is plain Q-learning. The model remembers only the last outcome, so it is exact only when moves do not slip.</p>' }
    };
    function idle() {
      const m = st.method, c = IDLE[m];
      const rows = [['discount γ', F(g.gamma, 2)], ['reward per step', F(g.step, 2)], ['slip', F(g.slip, 2)], ['states', String(mdp.S.length) + ' (+ ' + (mdp.n - mdp.S.length - g.t.filter(t => t === A.WALL).length) + ' terminal or pits)']];
      if (LEARN.includes(m)) rows.push(['α, ε, decay', `${m === 'mc' ? '1/N' : F(st.alpha, 2)}, ${F(st.eps, 2)}, ${F(st.decay, 3)}`]);
      if (m === 'dyna') rows.push(['planning steps n', String(st.n)]);
      if (m === 'pe' && peExact) rows.push(['exact V(start)', F(peExact[g.start], 4)], ['current V(start)', F(V[g.start], 4)]);
      return { kicker: NAMES[m] + (st.cmp && LEARN.includes(m) ? ' vs ' + NAMES[st.cmp] : ''), title: DP.includes(m) ? 'Dynamic programming: the model is known' : 'Learning from experience: no model', body: c.body + '<p>The world is a Markov decision process (MDP): in each cell (state) you pick an action, the world picks the next cell (perhaps with slip and wind) and pays a reward on entering it. Goals and pits that end the episode are terminal: their value is 0.</p>', tex: c.tex, rows, foot: 'Click a cell to see its backup or its last update with the numbers. ' + (st.view === 'q' ? 'In the Q view, click one of the four triangles.' : 'Switch the view to Q(s,a) to inspect single actions.') + (LEARN.includes(m) ? ' Click the yellow agent for its current episode, or the curve for one episode.' : '') };
    }
    const qBars = (q, best, C, label) => (ctx, w, h) => {
      const lo = Math.min(0, ...q), hi = Math.max(0, ...q), rng = Math.max(1e-9, hi - lo), bw = (w - 40) / 4, Y = v => 16 + (h - 34) * (1 - (v - lo) / rng);
      ctx.strokeStyle = C.line; ctx.beginPath(); ctx.moveTo(20, Y(0)); ctx.lineTo(w - 20, Y(0)); ctx.stroke();
      q.forEach((v, a) => { const x = 20 + a * bw + bw * 0.15; ctx.fillStyle = best.includes(a) ? C.purple : PG.rgba(C.blue, 0.7); ctx.fillRect(x, Math.min(Y(v), Y(0)), bw * 0.7, Math.abs(Y(v) - Y(0)) || 1); PG.text(ctx, GLY[a] + ' ' + F(v, 2), x + bw * 0.35, h - 8, { C, size: 10.5, align: 'center', color: C.ink2 }); });
      PG.text(ctx, label, 8, 8, { C, size: 10.5, color: C.ink2 });
    };
    function dpCell(s, sel, C) {
      const src = sel.kind === 'tri' ? V : prevV || V, b = A.backup(mdp, src, s), q = b.map(x => x.q), gam = g.gamma, B = A.bestSet(q);
      const m = st.method, pi = m === 'pe' ? currentPi()[s] : m === 'pi' ? piState.pi[s] : null;
      const kStr = lastKind === 'exact' || lastKind === 'improve' ? 'the current values' : prevV ? `k=${k - 1}` : 'k=0';
      const line = a => `Q(s,${ARW[a]})=` + b[a].terms.map(t => `${T.n(t.p, 2)}\\,[${T.n(t.r, 2)}+${T.n(gam, 2)}\\cdot ${pn(t.v, 3)}]`).join('+') + `=${T.n(q[a], 3)}`;
      const evalPhase = m === 'pe' || (m === 'pi' && lastKind !== 'improve' && !piState.done);
      let tex, body, res;
      if (sel.kind === 'tri') {
        const a = sel.a;
        return { kicker: `Cell ${cellName(s)} · action ${A.ANAME[a]}`, title: `Q(s, ${A.ANAME[a]}) = ${F(q[a], 3)}`, color: C.purple,
          body: `<p>The value of moving ${A.ANAME[a]} from this cell, as the triangle shows it: average, over the possible outcomes, the reward plus γ times the current value of where you land. An outcome that enters a terminal cell counts V = 0.</p>`,
          tex: [line(a)], rows: [['outcome', 'p · (r + γ V)']].concat(b[a].terms.map(t => [`→ ${cellName(t.fell !== false ? t.fell : t.s2)}${t.term ? ' (terminal)' : t.fell !== false ? ' (pit, back to start)' : ''}${t.dirs.length && t.dirs[0] !== a ? ` (slipped ${A.ANAME[t.dirs[0]]})` : ''}`, `${F(t.p, 2)} · (${F(t.r, 2)} + ${F(gam, 2)}·${F(t.v, 3)}) = ${F(t.p * (t.r + gam * t.v), 3)}`])) };
      }
      if (m === 'vi' || (m === 'pi' && !evalPhase)) {
        res = Math.max(...q);
        body = m === 'vi' ? `<p>Value iteration backs up each action from the values of the previous sweep and keeps the best. This gives the value drawn now${prevV ? '' : ' (no sweep yet: this is what the first sweep will give)'}.</p>` : `<p>Improvement: from the values of the current policy, the new policy picks the best action(s) here (the arrows). ${piState.done ? 'Nothing changed anywhere, so the policy is optimal.' : ''}</p>`;
        tex = [0, 1, 2, 3].map(line).concat([`V(s)=\\max_a Q(s,a)=${T.n(res, 3)}\\quad(${B.map(a => ARW[a]).join(',')})`]);
      } else {
        res = pi.reduce((t, p, a) => t + p * q[a], 0);
        body = lastKind === 'exact' ? '<p>Exact evaluation solved the linear system, so V is a fixed point of its own backup: averaging the policy\'s actions\' backups from V gives V again.</p>' : `<p>${m === 'pe' ? (st.pe === 'custom' ? 'Your policy' : 'The random policy') : 'The current policy'} averages its actions' backups (from the values of the previous sweep). This gives the value drawn now${prevV ? '' : ' (no sweep yet: this is what the first sweep will give)'}.</p>`;
        tex = [0, 1, 2, 3].filter(a => pi[a] > 0).map(line).concat([`V(s)=\\sum_a\\pi(a\\mid s)Q(s,a)=` + [0, 1, 2, 3].filter(a => pi[a] > 0).map(a => `${T.n(pi[a], 2)}\\cdot${pn(q[a], 3)}`).join('+') + `=${T.n(res, 3)}`]);
      }
      const rows = [['action', 'Q(s, a)']].concat(q.map((v, a) => [`${GLY[a]} ${A.ANAME[a]}${B.includes(a) ? ' <span class="rl-star">★ greedy</span>' : ''}`, F(v, 4)]));
      rows.push(['value drawn V(s)', F(V[s], 4)]);
      if (m === 'pe' && peExact) rows.push(['exact V_π(s)', F(peExact[s], 4)]);
      return { kicker: `Cell ${cellName(s)} · ${prevV ? 'sweep ' + k : 'before the first sweep'}`, title: `The Bellman backup gives ${F(res, 3)}`, color: C.purple, body: body + `<p>Each line: probability × (reward + γ × value of the next cell, ${kStr}). The purple dashes on the grid lead to the outcomes of the ${sel.kind === 'tri' ? 'chosen' : 'best'} action.</p>`, tex, rows, mini: qBars(q, B, C, 'Q(s, a) of the four actions; purple: greedy') };
    }
    function updateTex(rec, gam) {
      const sa = `Q(${cellName(rec.s)},${ARW[rec.a]})`;
      if (rec.kind === 'mc') return [`G=${T.n(rec.G, 3)}\\ \\text{(return after the first visit${rec.cut ? ', cut off at the cap' : ''})}`, `${sa}\\leftarrow ${pn(rec.old, 3)}+\\tfrac{1}{${rec.Nk}}\\big[${T.n(rec.G, 3)}-${pn(rec.old, 3)}\\big]=${T.n(rec.neu, 3)}`];
      let tgt;
      if (rec.term) tgt = `\\text{target}=r=${T.n(rec.r, 3)}\\quad(s'\\text{ is terminal: bootstrap }0)`;
      else if (rec.kind === 'sarsa') tgt = `\\text{target}=r+\\gamma Q(s',${ARW[rec.a2]})=${T.n(rec.r, 2)}+${T.n(gam, 2)}\\cdot${pn((rec.target - rec.r) / (gam || 1), 3)}=${T.n(rec.target, 3)}`;
      else if (rec.kind === 'esarsa') tgt = `\\text{target}=r+\\gamma\\sum_{a'}\\pi(a'\\mid s')Q(s',a')=${T.n(rec.r, 2)}+${T.n(gam, 2)}\\cdot${pn((rec.target - rec.r) / (gam || 1), 3)}=${T.n(rec.target, 3)}`;
      else tgt = `\\text{target}=r+\\gamma\\max_{a'}Q(s',a')=${T.n(rec.r, 2)}+${T.n(gam, 2)}\\cdot${pn((rec.target - rec.r) / (gam || 1), 3)}=${T.n(rec.target, 3)}`;
      return [tgt, `${sa}\\leftarrow ${pn(rec.old, 3)}+${T.n(rec.alpha, 2)}\\big[${T.n(rec.target, 3)}-${pn(rec.old, 3)}\\big]=${T.n(rec.neu, 3)}`];
    }
    function recText(rec) {
      if (rec.kind === 'mc') return `<p>Episode ${rec.ep + 1} ended after ${rec.len} steps${rec.cut ? ' (cut off at the step cap, so this return stops early and undercounts)' : ''}. Its first visit to this cell with action ${A.ANAME[rec.a]} was at step ${rec.t}; Monte Carlo averaged the return that followed into Q.</p>`;
      if (rec.kind === 'plan') return `<p>A <b>planning</b> update (number ${rec.planOf} after a real step): Dyna-Q replayed its remembered outcome of ${A.ANAME[rec.a]} here (reward ${F(rec.r, 2)}, next cell ${cellName(rec.s2)}).</p>`;
      return `<p>Episode ${rec.ep + 1}, step ${rec.t}: from ${cellName(rec.s)} the agent chose ${A.ANAME[rec.a]}${rec.T && rec.T.probs ? '' : ''}, received ${F(rec.r, 2)} and landed in ${cellName(rec.s2)}${rec.fell !== false && rec.fell != null ? ' (it fell into the pit and went back to the start)' : ''}${rec.term ? ', a terminal cell' : ''}.</p>`;
    }
    function compareTargets(rec, gam) {
      if (!rec.T || rec.term || rec.kind === 'mc' || rec.kind === 'plan' || rec.a2 == null) return '';
      const T3 = rec.T, greedy = T3.probs ? A.bestSet(T3.probs, 1e-12) : [], expl = !greedy.includes(rec.a2);
      return `<div class="rl-diff"><b>The same transition, three targets.</b> Next action a' = ${GLY[rec.a2]} ${A.ANAME[rec.a2]} (${expl ? 'an exploratory, non-greedy move' : 'greedy'}).<br>SARSA: r + γ Q(s', a') = ${F(T3.sarsa, 3)}<br>Q-learning: r + γ max Q(s', ·) = ${F(T3.q, 3)}<br>Expected SARSA: r + γ Σ π Q = ${F(T3.exp, 3)}<br>${Math.abs(T3.sarsa - T3.q) > 1e-9 ? 'They differ because a\' is not the greedy action: SARSA charges you for the exploration you will really do; Q-learning assumes you will act greedily.' : 'Here a\' is greedy, so SARSA and Q-learning agree.'}</div>`;
    }
    const histMini = (h, C, label) => (ctx, w, hh) => {
      if (!h || h.length < 2) { PG.text(ctx, 'Only one update so far.', w / 2, hh / 2, { C, align: 'center', size: 11, color: C.ink2 }); return; }
      const lo = Math.min(...h), hi = Math.max(...h), rg = Math.max(1e-9, hi - lo), X = i => 12 + (w - 24) * i / (h.length - 1), Y = v => 18 + (hh - 30) * (1 - (v - lo) / rg);
      ctx.beginPath(); h.forEach((v, i) => (i ? ctx.lineTo(X(i), Y(v)) : ctx.moveTo(X(i), Y(v)))); ctx.strokeStyle = C.purple; ctx.lineWidth = 2; ctx.stroke();
      PG.text(ctx, label, 8, 8, { C, size: 10.5, color: C.ink2 }); PG.text(ctx, F(hi, 2), w - 8, 18, { C, size: 10, align: 'right', color: C.ink2, mono: true }); PG.text(ctx, F(lo, 2), w - 8, hh - 10, { C, size: 10, align: 'right', color: C.ink2, mono: true });
    };
    function learnCell(s, sel, C) {
      const l = learnerOf(sel.slot), gam = g.gamma, q = l.qs(s), B = A.bestSet(q), probs = l.probs(s), meth = methodOf(sel.slot);
      const tag = cvs.length > 1 ? `${sel.slot} · ${NAMES[meth]} · ` : '';
      if (sel.kind === 'tri') {
        const a = sel.a, rec = l.last[s * 4 + a];
        return { kicker: `${tag}Cell ${cellName(s)} · action ${A.ANAME[a]}`, title: `Q(s, ${A.ANAME[a]}) = ${F(q[a], 3)}`, color: C.purple,
          body: rec ? `<p>Last update of this action (update ${rec.n} of ${l.updates}):</p>` + recText(rec) + compareTargets(rec, gam) : '<p>The agent has not tried this action here yet: Q keeps its initial value 0.</p>',
          tex: rec ? updateTex(rec, gam) : null, rows: [['times taken N(s, a)', String(l.NSA[s * 4 + a])], ['probability now (ε-greedy)', F(probs[a], 3)], ['greedy here?', B.includes(a) ? 'yes' : 'no']], mini: rec ? histMini(l.hist[s * 4 + a], C, 'Q(s, a) after each of its updates') : null };
      }
      const rec = l.lastAt[s];
      const rows = [['action', 'Q(s, a) · π(a|s)']].concat(q.map((v, a) => [`${GLY[a]} ${A.ANAME[a]}${B.includes(a) && !q.every(x => x === q[0]) ? ' <span class="rl-star">★</span>' : ''}`, `${F(v, 3)} · ${F(probs[a], 2)}`]));
      rows.push(['visits to this cell', String(l.visits[s])], ['V(s) = max Q', F(Math.max(...q), 3)]);
      if (LB && LA) { const o = sel.slot === 'B' ? LA : LB, qo = o.qs(s); rows.push([`${sel.slot === 'B' ? 'A' : 'B'} (${NAMES[methodOf(sel.slot === 'B' ? 'A' : 'B')]}): V, greedy`, `${F(Math.max(...qo), 3)}, ${A.bestSet(qo).map(a => GLY[a]).join('')}`]); }
      return { kicker: `${tag}Cell ${cellName(s)}`, title: rec ? `Last update here: Q(s, ${A.ANAME[rec.a]}) → ${F(rec.neu, 3)}` : 'Not updated yet', color: C.purple,
        body: rec ? recText(rec) + compareTargets(rec, gam) : '<p>No update has touched this cell yet. Run some steps or episodes.</p>', tex: rec ? updateTex(rec, gam) : null, rows, mini: qBars(q, q.every(x => x === q[0]) ? [] : B, C, 'Q(s, a) of the four actions; purple: greedy') };
    }
    function special(s, C) {
      const t = g.t[s];
      if (t === A.WALL) return { kicker: `Cell ${cellName(s)}`, title: 'A wall', body: '<p>Not a state. A move into a wall (or the edge) leaves you where you are, and you still pay the step reward.</p>' };
      if (t === A.PIT && g.pitReset) return { kicker: `Cell ${cellName(s)}`, title: `A pit: ${F(g.r[s], 2)} and back to the start`, color: C.rose, body: '<p>You never stand here: entering it pays its reward and puts you back on the start cell, so the episode goes on (cliff walking).</p>' };
      if (mdp.term[s]) return { kicker: `Cell ${cellName(s)} · terminal`, title: `${t === A.GOAL ? 'A goal' : 'A pit'}: entering pays ${F(g.r[s], 2)}`, color: t === A.GOAL ? C.green : C.rose, body: '<p>A terminal state ends the episode. Nothing comes after it, so its value is 0 and every backup that lands here uses V = 0 (it does not bootstrap). The reward is paid on the move into it.</p>', tex: 'V(\\text{terminal})=0,\\qquad Q(s,a)=r\\ \\text{for a move that ends here}' };
      return null;
    }
    const insp = PG.inspector(L.insp, {
      idle,
      explain: sel => {
        const C = PG.col();
        if (sel.kind === 'agent') {
          const l = learnerOf(sel.slot); if (!l || l.s < 0) return { title: 'Between episodes', body: '<p>The agent starts its next episode at the start cell.</p>' };
          const rec = l.lastAny;
          return { kicker: `${cvs.length > 1 ? sel.slot + ' · ' : ''}The agent`, title: `Episode ${l.ep + 1}, step ${l.t}: return so far ${F(l.G, 2)}`, color: C.gold,
            body: `<p>It stands in ${cellName(l.s)} and follows ε-greedy with ε = ${F(l.epsNow(), 3)}: the greedy action with probability 1 − ε + ε/4, any other with ε/4 each.</p>` + (rec ? recText(rec) : ''),
            tex: rec ? updateTex(rec, g.gamma) : null, rows: [['sum of rewards so far', F(l.G, 3)], ['steps this episode', String(l.t)], ['step cap', String(l.o.maxSteps)], ['episodes finished', String(l.ep)]] };
        }
        if (sel.kind === 'ep') {
          const i = sel.id, rows = [];
          [[LA, 'A', st.method], [LB, 'B', st.cmp]].forEach(([l, nm, m]) => { if (l && i < l.returns.length) rows.push([`${LB ? nm + ' · ' : ''}${NAMES[m]}`, `${F(l.returns[i], 2)} in ${l.lengths[i]} steps${l.truncated[i] ? ' (cut off)' : ''}`]); });
          return { kicker: `Episode ${i + 1}`, title: 'One point of the learning curve', body: '<p>The sum of all rewards collected in this episode (not discounted). Early episodes are long and costly; as Q improves they get shorter. With ε &gt; 0 the curve never settles completely: the agent keeps exploring.</p>', rows };
        }
        const s = sel.s; if (s == null || s >= mdp.n) return null;
        const sp = special(s, C); if (sp) return sp;
        if (isDP()) return dpCell(s, sel, C);
        if (!learnerOf(sel.slot)) return null;
        return learnCell(s, sel, C);
      },
      onPin: () => draw()
    });

    /* ---------- links ---------- */
    function save() {
      const o = { p: st.preset, m: st.method, v: st.view, seed: st.seed, slip: g.slip, step: g.step, gam: g.gamma, pit: g.pitReset ? 'reset' : 'end' };
      if (st.edited) o.g = A.encode(g);
      if (LEARN.includes(st.method)) Object.assign(o, { a: st.alpha, e: st.eps, dc: st.decay, n: st.n, cap: st.cap, cmp: st.cmp });
      if (st.method === 'pe') o.pe = st.pe; if (st.method === 'pi') o.pie = st.pie;
      if (!st.nums) o.nums = 0; if (!st.path) o.path = 0;
      api.save(o);
    }

    /* ---------- start ---------- */
    if (st.pe === 'custom') optimalArrows();
    syncWorldControls(); methodControls(); makeRunner(); buildStage(); resetRun();
    const offR = PG.onResize(L.stage, () => draw()), offT = PG.onTheme(() => draw());
    api.about(`<h2>How to use this lab</h2>
<ul><li><b>Pick a world and a method.</b> "Start from" loads a classic world. Dynamic programming methods (policy evaluation, value iteration, policy iteration) know the world's rules and sweep over all cells; press Sweep or Play. Learning methods (Monte Carlo, SARSA, expected SARSA, Q-learning, Dyna-Q) do not know the rules: a yellow agent walks the grid and learns from what happens. Step moves it once; Play at "Fast" or "Max" runs many episodes per frame.</li>
<li><b>Inspect.</b> Hover or click a cell. For dynamic programming you see its Bellman backup: every action's probability-weighted sum of reward plus discounted next value, with the numbers. For a learner you see the last update of Q at that cell, and the SARSA, Q-learning and expected SARSA targets of that same transition. In the Q(s,a) view each cell has four triangles, one per action: click one. Click the agent for its episode so far, or the learning curve for one episode. Esc clears a pin. Cells are numbered (column, row) from the top left.</li>
<li><b>Edit the world.</b> Choose a tool (Wall, Pit, Goal, Start, Wind) and click or drag on the grid. Wind cycles a column's upward push 0, 1, 2. The sliders set the goal and pit rewards, the slip probability (moves go to either side), the reward per step and the discount γ. Dynamic programming keeps its values when you edit, so you can watch them re-flow.</li>
<li><b>Compare.</b> With a learning method, "Compare with" runs a second learner on the same world with the same random seed and draws both, with both learning curves.</li></ul>
<h2>Things to try</h2>
<ul><li><b>Safe or optimal?</b> Cliff walking, SARSA compared with Q-learning, ε = 0.1, α = 0.5, Play at Fast for 500 episodes. Which path does each greedy route (purple) take, and which learner collects more reward per episode while learning? Then set ε decay to 0.99: what happens to the difference?</li>
<li><b>Textbook values.</b> Small 4 × 4 classic, policy evaluation of the uniform random policy, Play until converged. Click cells: do you get −14, −20 and −22? Switch to value iteration: how many sweeps until it stops?</li>
<li><b>Risk.</b> The 4 × 3 world with value iteration. Set the reward per step to −0.04, then −0.4, then 0. Why does the policy next to the pit change, and why does it walk into the wall at 0?</li>
<li><b>Discounting.</b> Four rooms with value iteration at γ = 0.95, then 0.7. Read V(start) and watch how fast the values fade with distance from the goal: what is V two cells from the goal, and why is it γ?</li>
<li><b>Planning pays.</b> Four rooms, Dyna-Q with n = 20 against Q-learning (Compare with), 50 episodes. How many episodes does each need before the curve flattens?</li>
<li><b>Wind.</b> Windy grid world with SARSA for 200 episodes. Then raise the slip to 0.2: why do the arrows near the goal change?</li>
<li><b>Policy iteration is fast.</b> Maze with traps, policy iteration with exact evaluation: count the rounds (purple dots mark cells whose action changed).</li></ul>
<p>Every algorithm is written from scratch for this page and checked against an independent NumPy model of the same world: the policy evaluation matches the linear solve \\((I-\\gamma P_\\pi)V=r_\\pi\\), value iteration satisfies the Bellman optimality equation and equals policy iteration, and Q-learning converges to the optimal Q.</p>`);
    return { destroy() { runner && runner.stop(); offR(); offT(); insp.destroy(); cancelAnimationFrame(dsoon); } };
  });
})();
