/* Diffusion and generative lab (#play-generative): one 2-D target shape, five ways to generate samples like it.
   Gaussian mixture (EM), kernel density, a GAN and a VAE trained live, and diffusion (DDPM and DDIM) with an exact
   oracle score, a smoothed oracle or a small noise-prediction network trained live. The Inspector explains any
   generated sample, training point, mixture component, latent point, diffusion particle or place on the plane with
   the numbers of the same objects that draw the picture (generative-algo.js). */
(function () {
  'use strict';
  const M = window.PGM, A = window.PGA.generative, T = PG.tex, F = PG.fmt;
  const BOX = { x0: -2.4, x1: 2.4, y0: -2.4, y1: 2.4 }, ZBOX = { x0: -3, x1: 3, y0: -3, y1: 3 };
  const NG = 300;   // generated samples (and diffusion particles)
  const METHODS = [['gmm', 'Mixture'], ['kde', 'KDE'], ['gan', 'GAN'], ['vae', 'VAE'], ['diff', 'Diffusion']];
  const NAME = { gmm: 'Gaussian mixture (EM)', kde: 'Kernel density estimate', gan: 'Generative adversarial network', vae: 'Variational autoencoder', diff: 'Diffusion model' };
  const TSTEPS = [25, 50, 100, 200, 500, 1000];
  const SCORE = { oracle: 'exact oracle', smooth: 'smoothed oracle', net: 'trained network' };
  const vec = (v, d) => `(${F(v[0], d == null ? 3 : d)}, ${F(v[1], d == null ? 3 : d)})`;
  const tv = (v, d) => T.vec(v, d == null ? 3 : d);

  if (!document.getElementById('generative-style')) {
    const s = document.createElement('style'); s.id = 'generative-style';
    s.textContent = '.pg-stage.gn-stage{grid-template-columns:minmax(0,1.55fr) minmax(0,1fr);grid-template-rows:minmax(0,1.15fr) minmax(0,1fr)}'
      + '.gn-stage .gn-main{grid-row:1/3}.gn-bar{display:inline-block;height:.6em;background:var(--c);border-radius:2px;vertical-align:middle;margin-right:.3em}'
      + '.gn-sw{display:inline-block;width:.75em;height:.75em;border-radius:50%;background:var(--c);vertical-align:-.05em;margin-right:.25em}'
      + '.gn-warn{color:var(--p-rose);font-weight:700}'
      + '@media (max-width:760px){.pg-stage.gn-stage{grid-template-columns:minmax(0,1fr);grid-template-rows:auto auto auto}.gn-stage .gn-main{grid-row:auto}.pg-stage .pg-cv.gn-side{min-height:56vw}.pg-stage .pg-cv.gn-chart{min-height:44vw}}';
    document.head.appendChild(s);
  }

  PG.register('generative', function (body, api) {
    const P = api.params;
    const num = (v, d, lo, hi) => { const x = parseFloat(v); return v != null && v !== '' && isFinite(x) ? Math.min(hi, Math.max(lo, x)) : d; };
    const pick = (v, list, d) => (list.includes(v) ? v : d);
    const st = {
      target: pick(P.t, Object.keys(A.TARGETS).concat(['draw']), 'ring'), n: Math.round(num(P.n, 300, 40, 600)), seed: Math.round(num(P.seed, 1, 1, 9999)),
      method: pick(P.m, METHODS.map(m => m[0]), 'diff'), mode: 'inspect',
      K: Math.round(num(P.K, 8, 1, 16)), h: num(P.h, 0.1, 0.01, 0.8),
      lrD: num(P.lrd, 1e-3, 1e-4, 1e-2), lrG: num(P.lrg, 1e-3, 1e-4, 1e-2), kD: Math.round(num(P.kd, 1, 1, 5)), loss: pick(P.loss, ['ns', 'mm'], 'ns'), arrows: P.arr !== '0',
      beta: num(P.beta, 1, 0.01, 10), dnoise: P.dn !== '0',
      proc: pick(P.proc, ['rev', 'fwd'], 'rev'), T: pick(+P.T, TSTEPS, 200), sched: pick(P.sc, ['linear', 'cosine'], 'cosine'), S: Math.round(num(P.S, 200, 1, 200)),
      score: pick(P.sm, ['oracle', 'smooth', 'net'], 'oracle'), bw: num(P.bw, 0.12, 0.02, 0.5), sampler: pick(P.sp, ['ddpm', 'ddim'], 'ddpm'),
      cmp: pick(P.cmp, ['off', 'sampler', 'steps'], 'off'), S2: Math.round(num(P.s2, 10, 1, 200)), field: P.fld === '1', k: 0
    };
    st.S = Math.min(st.S, st.T); st.S2 = Math.min(st.S2, st.T);

    /* ---------- state of the data and the models ---------- */
    let X = [], Xe = [], Eref = NaN, baseCopy = NaN, dataVer = 0;
    let bank = [], bank2 = [], fwdEps = [];
    let gmm = null, gmmIt = 0, gmmLL = [], kdeCurve = null, ganM = null, vaeM = null, netM = null;
    let sch = A.schedule(st.T, st.sched), res = null, resB = null, gen = [], metCache = null;
    let dead = false, zRound = 0, xRound = 0, netTrain = 0, netCap = 0, netFrames = 0, latentPick = null, ptDrag = false, lastPaint = null;
    const paintR = M.rng(4242);

    /* ---------- layout ---------- */
    const L = PG.layout(body);
    L.stage.classList.add('gn-stage');
    const cvMain = PG.canvas(L.stage, { label: 'The plane: the target samples (faint) and the generated samples on top', drag: true, cls: 'gn-main' });
    const cvTop = PG.canvas(L.stage, { label: 'A linked view for the chosen method', caption: ' ', cls: 'gn-side' });
    const cvBot = PG.canvas(L.stage, { label: 'Training curves or the noise schedule', caption: ' ', focus: false, cls: 'gn-chart' });
    const capTop = cvTop.wrap.querySelector('.pg-cap'), capBot = cvBot.wrap.querySelector('.pg-cap');

    const gData = PG.ui.group(L.rail, 'Target');
    PG.ui.select(gData, { label: 'Shape', value: st.target, options: Object.entries(A.TARGETS).concat([['draw', 'Draw your own (paint points)']]), onChange: v => { st.target = v; newData(true); syncRail(); } });
    const sN = PG.ui.slider(gData, { label: 'Training points', min: 40, max: 600, step: 20, value: st.n, onChange: v => { st.n = v; newData(false); } });
    const bNew = PG.ui.buttons(gData, [{ label: 'New sample', onClick: () => { st.seed++; newData(false); } }, { label: 'Clear', onClick: () => { X = []; dataChanged(false); } }]);
    const segMode = PG.ui.seg(gData, { label: 'Clicking the plane', value: 'inspect', options: [['inspect', 'Inspect', 'Click to explain'], ['paint', 'Paint', 'Drag to paint training points'], ['erase', 'Erase', 'Drag to erase training points']], onChange: v => { st.mode = v; } });
    const gMeth = PG.ui.group(L.rail, 'Method');
    PG.ui.seg(gMeth, { value: st.method, options: METHODS.map(([k, t]) => [k, t, NAME[k]]), onChange: v => { setMethod(v); } });
    const gOpt = PG.ui.group(L.rail, 'Settings');
    const gRun = PG.ui.group(L.rail, 'Run');
    const runOpts = { step: () => stepMethod(), reset: () => resetMethod(), draw: () => frameDraw(), toEnd: () => toEnd(), speeds: [['Slow', 1], ['Normal', 4], ['Fast', 12]], speed: 1, visible: () => cvMain.visible(), done: () => afterRun() };
    const runner = PG.runner(gRun, runOpts);
    const runNote = PG.ui.note(gRun, '');
    runner.el.addEventListener('click', e => {   // pressing Generate at the end of the timeline starts it again
      if (st.method !== 'diff' || runner.playing() || e.target.closest('button') !== runner.el.querySelector('button')) return;
      const end = st.proc === 'rev' ? (res ? res.ts.length - 1 : 0) : st.T;
      if (st.k >= end) { st.k = 0; kf = 0; if (sScrub) sScrub.set(0, true); computeGen(); }
    }, true);
    const gExtra = PG.el(gRun, 'div');
    const gMet = PG.ui.group(L.rail, 'Quality');
    let met = null;
    const metNote = PG.ui.note(gMet, '');

    function syncRail() {
      bNew.btns[1].hidden = st.target !== 'draw';
      segMode.el.hidden = st.target !== 'draw';
      sN.el.hidden = st.target === 'draw';
      if (st.target !== 'draw') { st.mode = 'inspect'; segMode.set('inspect', true); }
    }

    /* ---------- settings of each method ---------- */
    const logSlider = (g, o) => PG.ui.slider(g, { label: o.label, min: Math.round(Math.log10(o.lo) * 20), max: Math.round(Math.log10(o.hi) * 20), step: 1, value: o.value, map: v => +Math.pow(10, v / 20).toPrecision(2), unmap: v => Math.round(Math.log10(v) * 20), fmt: o.fmt || (v => (v >= 1 ? v.toPrecision(3) : v.toPrecision(2))), onInput: o.onInput, onChange: o.onChange });
    let sScrub = null;
    function buildOptions() {
      gOpt.innerHTML = ''; gExtra.innerHTML = ''; sScrub = null;
      PG.el(gOpt, 'h3', 'pg-gh', NAME[st.method]);
      const m = st.method;
      if (m === 'gmm') {
        PG.ui.slider(gOpt, { label: 'Components K', min: 1, max: 16, value: st.K, onChange: v => { st.K = v; insp.pin(null); fitGMM(true); update(true); } });
        PG.ui.note(gOpt, 'Changing K starts EM again from k-means++ starting means and runs it to convergence. Reset, then Step, to watch each E and M step.');
      } else if (m === 'kde') {
        logSlider(gOpt, { label: 'Bandwidth h', lo: 0.01, hi: 0.8, value: st.h, fmt: v => v.toFixed(3), onInput: v => { st.h = v; update(true); } });
        PG.ui.note(gOpt, 'Nothing to train: every sample is a training point plus Gaussian noise of width h. The lower chart scores each h by energy distance.');
      } else if (m === 'gan') {
        logSlider(gOpt, { label: 'Discriminator learning rate', lo: 1e-4, hi: 1e-2, value: st.lrD, onInput: v => { st.lrD = v; if (ganM) ganM.optD.lr = v; save(); } });
        logSlider(gOpt, { label: 'Generator learning rate', lo: 1e-4, hi: 1e-2, value: st.lrG, onInput: v => { st.lrG = v; if (ganM) ganM.optG.lr = v; save(); } });
        PG.ui.slider(gOpt, { label: 'D steps per G step', min: 1, max: 5, value: st.kD, onInput: v => { st.kD = v; save(); } });
        PG.ui.seg(gOpt, { label: 'Generator loss', value: st.loss, options: [['ns', 'Non-saturating', '−log D(G(z))'], ['mm', 'Minimax', 'log(1 − D(G(z)))']], onChange: v => { st.loss = v; if (ganM) ganM.loss = v; save(); draw(); insp.refresh(); } });
        PG.ui.check(gOpt, { label: 'Generator gradient arrows', value: st.arrows, onChange: v => { st.arrows = v; save(); draw(); } });
        PG.ui.buttons(gExtra, [{ label: 'One D step', title: 'Train only the discriminator once', onClick: () => { runner.stop(); ensureNets(); ganM.dStep(X); computeGen(); update(true); } }, { label: 'One G step', title: 'Train only the generator once', onClick: () => { runner.stop(); ensureNets(); ganM.gStep(); computeGen(); update(true); } }]);
      } else if (m === 'vae') {
        logSlider(gOpt, { label: 'KL weight β', lo: 0.01, hi: 10, value: st.beta, onInput: v => { st.beta = v; if (vaeM) vaeM.beta = v; save(); insp.refresh(); } });
        PG.ui.check(gOpt, { label: 'Add decoder noise σₓ = 0.1 to samples', value: st.dnoise, onChange: v => { st.dnoise = v; computeGen(); update(true); } });
        PG.ui.note(gOpt, 'Click the latent view (right) to decode any z.');
      } else {
        PG.ui.seg(gOpt, { label: 'Process', value: st.proc, options: [['rev', 'Reverse (generate)'], ['fwd', 'Forward (add noise)']], onChange: v => { st.proc = v; st.k = 0; kf = 0; insp.pin(null); buildOptions(); update(true); } });
        PG.ui.select(gOpt, { label: 'Diffusion steps T', value: String(st.T), options: TSTEPS.map(t => [String(t), String(t)]), onChange: v => { st.T = +v; st.S = Math.min(st.S, st.T); st.S2 = Math.min(st.S2, st.T); newSchedule(); buildOptions(); } });
        PG.ui.seg(gOpt, { label: 'Noise schedule', value: st.sched, options: [['linear', 'Linear'], ['cosine', 'Cosine']], onChange: v => { st.sched = v; newSchedule(); } });
        if (st.proc === 'rev') {
          PG.ui.slider(gOpt, { label: 'Sampling steps', min: 1, max: Math.min(200, st.T), value: st.S, onChange: v => { st.S = v; resample(); buildOptions(); update(true); } });
          PG.ui.seg(gOpt, { label: 'Sampler', value: st.sampler, options: [['ddpm', 'DDPM', 'Stochastic: adds fresh noise each step'], ['ddim', 'DDIM / ODE', 'Deterministic (η = 0), a discretized probability-flow ODE']], onChange: v => { st.sampler = v; resample(); update(true); } });
        }
        PG.ui.seg(gOpt, { label: 'Score (denoiser)', value: st.score, options: [['oracle', 'Exact oracle'], ['smooth', 'Smoothed'], ['net', 'Network']], onChange: v => { st.score = v; insp.pin(null); if (v === 'net') { ensureNets(); if (!netM.it) startNet(); } else stopNet(); resample(); buildOptions(); update(true); } });
        if (st.score === 'smooth') logSlider(gOpt, { label: 'Smoothing bandwidth', lo: 0.02, hi: 0.5, value: st.bw, fmt: v => v.toFixed(3), onChange: v => { st.bw = v; resample(); update(true); } });
        if (st.score === 'net') PG.ui.buttons(gOpt, [{ label: netTrain ? 'Pause training' : 'Train network', primary: true, onClick: () => { netTrain ? stopNet() : startNet(); buildOptions(); } }, { label: 'New network', onClick: () => { stopNet(); netM = A.epsNet({ seed: st.seed }); resample(); buildOptions(); update(true); } }]);
        PG.ui.check(gOpt, { label: 'Score field (arrows)', value: st.field, onChange: v => { st.field = v; save(); draw(); } });
        if (st.proc === 'rev') {
          PG.ui.seg(gOpt, { label: 'Compare (right panel)', value: st.cmp, options: [['off', 'Off'], ['sampler', 'Other sampler'], ['steps', 'Other step count']], onChange: v => { st.cmp = v; resample(); buildOptions(); update(true); } });
          if (st.cmp === 'steps') PG.ui.slider(gOpt, { label: 'Steps in the right panel', min: 1, max: Math.min(200, st.T), value: st.S2, onChange: v => { st.S2 = v; resample(); update(true); } });
        }
        const nk = Math.max(1, A.timesteps(st.T, st.S).length - 1);
        sScrub = PG.ui.slider(gExtra, { label: st.proc === 'rev' ? 'Reverse process: step' : 'Forward process: step', min: 0, max: st.proc === 'rev' ? nk : st.T, value: st.k, fmt: v => 't = ' + curT(v), onInput: v => { runner.stop(); st.k = v; kf = v; update(true); } });
        PG.ui.buttons(gExtra, [{ label: 'New noise', title: 'Draw new starting noise x_T and new DDPM noise z', onClick: () => { xRound++; zRound = 0; resample(); update(true); } }].concat(st.proc === 'rev' ? [{ label: 'New z only', title: 'Keep the starting noise x_T; draw new noise z for the DDPM steps', onClick: () => { zRound++; resample(); update(true); } }] : []));
      }
      // the runner's meaning changes with the method
      runner.el.hidden = m === 'kde';
      runOpts.playLabel = m === 'diff' ? (st.proc === 'rev' ? 'Generate' : 'Add noise') : m === 'gmm' ? 'Run EM' : 'Train';
      runner.el.querySelectorAll('button')[1].textContent = m === 'gmm' ? 'EM step' : m === 'diff' ? 'Step' : 'Step';
      runner.stop();
      gMet.querySelectorAll('.pg-met').forEach(e => e.remove());
      met = PG.ui.metrics(gMet, ['Energy distance', 'Ring modes', { gmm: 'Log-lik / pt', kde: 'Bandwidth h', gan: 'G steps', vae: 'ELBO / pt', diff: 'Copies' }[m]]);
      gMet.insertBefore(met.el, metNote);
      runInfo();
    }
    function curT(k) {
      if (st.method !== 'diff') return 0;
      if (st.proc === 'fwd') return Math.round(k);
      return res ? res.ts[Math.min(k, res.ts.length - 1)] : st.T;
    }

    /* ---------- data ---------- */
    function newData(resetNets) {
      if (st.target === 'draw') { if (resetNets) X = []; }
      else X = A.target(st.target, st.n, st.seed);
      dataChanged(resetNets);
    }
    function dataChanged(resetNets) {
      dataVer++;
      Xe = st.target === 'draw' ? X : A.target(st.target, 400, 9000 + st.seed);
      Eref = st.target === 'draw' ? NaN : A.energy(A.target(st.target, NG, 7000 + st.seed), Xe);
      baseCopy = st.target === 'draw' || !X.length ? NaN : A.copies(A.target(st.target, NG, 5000 + st.seed), X);
      bank = A.noiseBank(NG, 1000 + st.seed); bank2 = A.noiseBank(NG, 2000 + st.seed);
      fwdEps = A.noiseBank(Math.max(1, X.length), 3000 + st.seed).map(b => b.z);
      if (resetNets) { stopNet(); ganM = vaeM = netM = null; latentPick = null; }
      ensureNets();
      fitGMM(true); kdeCurve = null; resample();
      insp.pin(null); save(); update(true);
    }
    const median = a => { if (!a.length) return NaN; const b = a.slice().sort((p, q) => p - q); return b[Math.floor(b.length / 2)]; };
    function ensureNets() {
      if (!ganM) ganM = A.gan({ seed: st.seed, lrD: st.lrD, lrG: st.lrG, loss: st.loss });
      if (!vaeM) vaeM = A.vae({ seed: st.seed, beta: st.beta });
      if (!netM) netM = A.epsNet({ seed: st.seed });
    }
    function save() {
      const o = { t: st.target, n: st.n, seed: st.seed, m: st.method };
      if (st.method === 'gmm') o.K = st.K;
      if (st.method === 'kde') o.h = st.h;
      if (st.method === 'gan') Object.assign(o, { lrd: st.lrD, lrg: st.lrG, kd: st.kD, loss: st.loss, arr: st.arrows ? '' : 0 });
      if (st.method === 'vae') Object.assign(o, { beta: st.beta, dn: st.dnoise ? '' : 0 });
      if (st.method === 'diff') Object.assign(o, { proc: st.proc, T: st.T, sc: st.sched, S: st.S, sm: st.score, bw: st.score === 'smooth' ? st.bw : '', sp: st.sampler, cmp: st.cmp === 'off' ? '' : st.cmp, s2: st.cmp === 'steps' ? st.S2 : '', fld: st.field ? 1 : '' });
      api.save(o);
    }

    /* ---------- the methods ---------- */
    function fitGMM(converge) {
      gmmLL = []; gmmIt = 0;
      if (X.length < 2) { gmm = null; return; }
      gmm = A.gmmInit(X, Math.min(st.K, X.length), st.seed);
      gmmLL.push(A.gmmLogLik(X, gmm));
      if (converge) for (let i = 0; i < 400; i++) if (!gmmStepOnce()) break;
    }
    function gmmStepOnce() {
      if (!gmm) return false;
      gmm = A.gmmStep(X, gmm, 1e-6); gmmIt++;
      const ll = A.gmmLogLik(X, gmm); gmmLL.push(ll);
      return !(Math.abs(ll - gmmLL[gmmLL.length - 2]) < 1e-7 || gmmIt >= 1000);
    }
    function newSchedule() { insp.pin(null); sch = A.schedule(st.T, st.sched); st.k = Math.min(st.k, st.proc === 'rev' ? st.S : st.T); resample(); buildOptions(); update(true); }
    function scoreModel() { return A.scoreModel(st.score, { X, h: st.bw, net: netM }); }
    function resample() {
      const oldEnd = res ? res.ts.length - 1 : -1, wasEnd = st.k >= oldEnd;
      res = resB = null;
      if (!X.length || (st.score === 'net' && !netM)) return;
      const mdl = scoreModel(), seed = 31 * st.seed + 7 + 104729 * xRound, zseed = 977 * st.seed + 7919 * zRound + 13;
      res = A.sample({ sch, steps: st.S, N: NG, seed, zseed, sampler: st.sampler, model: mdl });
      if (st.cmp !== 'off') resB = A.sample({ sch, steps: st.cmp === 'steps' ? st.S2 : st.S, N: NG, seed, zseed, sampler: st.cmp === 'sampler' ? (st.sampler === 'ddpm' ? 'ddim' : 'ddpm') : st.sampler, model: mdl, xT: res.path[0] });
      if (st.proc === 'rev') { const end = res.ts.length - 1; st.k = wasEnd ? end : Math.min(st.k, end); kf = runner.playing() ? Math.min(kf, end) : st.k; }
    }
    // the generated samples of the current method, each { x, ... } (what the Inspector explains)
    function computeGen() {
      const m = st.method;
      if (m === 'gmm') gen = gmm ? A.gmmSample(gmm, bank) : [];
      else if (m === 'kde') gen = A.kdeSample(X, st.h, bank);
      else if (m === 'gan') gen = bank.map(b => ({ x: ganM.gen(b.z), z: b.z }));
      else if (m === 'vae') gen = bank.map((b, i) => { const mu = vaeM.decode(b.z), e = bank2[i].z, x = st.dnoise ? [mu[0] + vaeM.sx * e[0], mu[1] + vaeM.sx * e[1]] : mu; return { x, z: b.z, mean: mu, e }; });
      else if (st.proc === 'fwd') { const ab = sch.abar[curT(st.k)]; gen = X.map((x0, i) => ({ x: A.noisy(x0, fwdEps[i] || [0, 0], ab) })); }
      else gen = res ? res.path[Math.min(st.k, res.path.length - 1)].map(x => ({ x })) : [];
      metCache = null;
    }

    /* ---------- running: EM steps, training, or playing the diffusion timeline ---------- */
    let kf = 0, frames = 0, lastInsp = 0;
    function stepMethod() {
      const m = st.method;
      if (m === 'gmm') { if (gmmIt === 0 && !gmm) return false; const more = gmmStepOnce(); computeGen(); return more; }
      if (m === 'gan') { if (!X.length) return false; ganM.optD.lr = st.lrD; ganM.optG.lr = st.lrG; ganM.step(X, st.kD); return ganM.optG.t < 60000; }
      if (m === 'vae') { if (!X.length) return false; vaeM.step(X); return vaeM.it < 60000; }
      if (m === 'diff') {
        const end = st.proc === 'rev' ? (res ? res.ts.length - 1 : 0) : st.T;
        if (st.k >= end) return false;
        if (runner.playing()) { kf = Math.min(end, Math.max(kf, st.k) + Math.max(1, end) / 240); st.k = Math.floor(kf + 1e-9); } else { st.k++; kf = st.k; }
        if (sScrub) sScrub.set(st.k, true);
        computeGen(); return st.k < end;
      }
      return false;
    }
    function resetMethod() {
      const m = st.method;
      if (m === 'gmm') fitGMM(false);
      if (m === 'gan') ganM = A.gan({ seed: st.seed, lrD: st.lrD, lrG: st.lrG, loss: st.loss });
      if (m === 'vae') vaeM = A.vae({ seed: st.seed, beta: st.beta });
      if (m === 'diff') { st.k = 0; kf = 0; if (sScrub) sScrub.set(0, true); }
      computeGen(); update(true);
    }
    function toEnd() {   // reduced motion: jump to a finished state
      const m = st.method;
      if (m === 'gmm') { for (let i = 0; i < 500; i++) if (!gmmStepOnce()) break; }
      else if (m === 'gan' && X.length) { for (let i = 0; i < 1000; i++) ganM.step(X, st.kD); }
      else if (m === 'vae' && X.length) { for (let i = 0; i < 1000; i++) vaeM.step(X); }
      else if (m === 'diff') { st.k = st.proc === 'rev' ? (res ? res.ts.length - 1 : 0) : st.T; kf = st.k; if (sScrub) sScrub.set(st.k, true); }
      computeGen(); update(true);
    }
    function afterRun() { computeGen(); update(true); }
    function frameDraw() {
      frames++;
      if (st.method === 'gan' || st.method === 'vae') computeGen();
      draw(); runInfo();
      const playing = runner.playing();
      if (!playing || frames % 12 === 0) metrics();
      const now = performance.now(); if (!playing || now - lastInsp > 250) { lastInsp = now; insp.refresh(); }
    }
    function runInfo() {
      const m = st.method;
      const txt = m === 'gmm' ? `EM iteration ${gmmIt}` : m === 'gan' ? `D steps ${ganM ? ganM.it : 0} · G steps ${ganM ? ganM.optG.t : 0}` : m === 'vae' ? `step ${vaeM ? vaeM.it : 0}` : m === 'diff' ? `t = ${curT(st.k)} of ${st.T}` : '';
      runner.info(txt);
      runNote.innerHTML = m === 'diff' && st.score === 'net' ? `Network: ${netM ? netM.it : 0} training steps${netTrain ? ' (training…)' : ''}.` : m === 'kde' ? 'Kernel density has nothing to train.' : '';
    }
    // the diffusion network trains in its own loop, so you can scrub the timeline while it learns
    let netRaf = 0;
    function startNet() {
      ensureNets(); if (!X.length) return;
      if (PG.reduced()) { for (let i = 0; i < 1500; i++) netM.step(X, sch); resample(); computeGen(); update(true); return; }
      netTrain = 1; netCap = netM.it + 4000; netFrames = 0;
      const loop = () => {
        netRaf = 0;
        if (!netTrain) return;
        if (!cvMain.visible()) { stopNet(); return; }
        for (let i = 0; i < 6; i++) netM.step(X, sch);
        netFrames++;
        if (netFrames % 45 === 0 && st.method === 'diff' && st.score === 'net') { resample(); computeGen(); metrics(); insp.refresh(); }
        if (st.method === 'diff') { drawChart(); runInfo(); if (netFrames % 45 === 0) draw(); }
        if (netM.it >= netCap) { stopNet(); if (st.method === 'diff') buildOptions(); return; }
        netRaf = requestAnimationFrame(loop);
      };
      netRaf = requestAnimationFrame(loop);
    }
    function stopNet() {
      const was = netTrain; netTrain = 0; cancelAnimationFrame(netRaf); netRaf = 0;
      if (was && !dead && st.method === 'diff' && st.score === 'net') { resample(); computeGen(); update(true); }
    }
    function setMethod(v) {
      runner.stop(); st.method = v; latentPick = null;
      ensureNets(); computeGen(); insp.pin(null); buildOptions(); save(); update(true);
      if ((v === 'gan' && ganM.it === 0) || (v === 'vae' && vaeM.it === 0)) { if (X.length) runner.play(); }
      if (v === 'diff' && st.score === 'net' && netM.it === 0) startNet();
    }

    /* ---------- metrics ---------- */
    function metrics() {
      if (!met) return;
      const G = gen.map(g => g.x);
      if (!metCache) {
        const E = G.length && Xe.length ? A.energy(G, Xe) : NaN, rm = st.target === 'ring' && G.length ? A.ringModes(G) : null;
        metCache = { E, rm, cp: st.method === 'diff' && st.proc === 'rev' && G.length && X.length ? A.copies(G, X) : NaN };
      }
      const c = metCache, m = st.method;
      const third = m === 'gmm' ? (gmm ? F(gmmLL[gmmLL.length - 1], 3) : '–') : m === 'kde' ? F(st.h, 3) : m === 'gan' ? String(ganM.optG.t) : m === 'vae' ? (vaeM.hist.length ? F(ema(vaeM.hist.map(h => h.elbo)), 2) : '–') : (st.proc === 'rev' && isFinite(c.cp) ? (100 * c.cp).toFixed(0) + '%' : '–');
      met.set(F(c.E, 4), c.rm ? `${c.rm.covered} / 8` : 'n/a', third);
      let note = isFinite(Eref) ? `A fresh sample from the target scores about ${F(Eref, 4)}. ` : (st.target === 'draw' ? 'Drawn data: scored against your points. ' : '');
      if (c.rm) note += `${(100 * c.rm.quality).toFixed(0)}% of the samples land within 3σ of a ring center. `;
      if (m === 'diff' && st.proc === 'rev' && isFinite(c.cp)) note += `Copies: ${(100 * c.cp).toFixed(0)}% of the samples lie within 0.01 of a training point${isFinite(baseCopy) ? ` (a fresh target sample: ${(100 * baseCopy).toFixed(0)}%)` : ''}${isFinite(baseCopy) && c.cp > 2 * baseCopy + 0.05 ? ': the model is copying its training data.' : '.'}`;
      if (m === 'diff' && st.proc === 'rev' && st.k < (res ? res.ts.length - 1 : 0)) note += ' (Scores the particles at the scrubbed step.)';
      if (!X.length) note = 'No training points yet: choose Paint and drag on the plane.';
      metNote.textContent = note;
    }
    const ema = a => { let s = a[0]; for (let i = 1; i < a.length; i++) s = 0.97 * s + 0.03 * a[i]; return s; };

    /* ---------- drawing helpers ---------- */
    const box = (c, B) => { const f = c.fit(); return { f, v: PG.view(B || BOX, f.w, f.h, { equal: true, pad: 8 }) }; };
    const zcolor = (z, C) => { const u = M.clamp((z[0] + 2.5) / 5, 0, 1), w = M.clamp((z[1] + 2.5) / 5, 0, 1); return PG.mix(PG.mix(C.rose, C.gold, u), PG.mix(C.blue, C.teal, u), w); };
    const heatCache = {};
    // a scalar field over the view, sampled every res pixels and painted through an offscreen canvas (cached by key)
    function heat(ctx, v, key, res, f, colorize) {
      let g = heatCache[key];
      if (!g) {
        const W = Math.ceil(v.w / res), H = Math.ceil(v.h / res), vals = new Float64Array(W * H);
        for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) vals[j * W + i] = f(v.ix((i + 0.5) * res), v.iy((j + 0.5) * res));
        for (const k in heatCache) delete heatCache[k];
        g = heatCache[key] = { W, H, vals, res };
      }
      const off = document.createElement('canvas'); off.width = g.W; off.height = g.H;
      const oc = off.getContext('2d'), img = oc.createImageData(g.W, g.H);
      let mx = -Infinity; for (const x of g.vals) if (x > mx) mx = x;
      for (let k = 0; k < g.vals.length; k++) { const c = colorize(g.vals[k], mx); img.data[4 * k] = c[0]; img.data[4 * k + 1] = c[1]; img.data[4 * k + 2] = c[2]; img.data[4 * k + 3] = c[3]; }
      oc.putImageData(img, 0, 0);
      ctx.save(); ctx.imageSmoothingEnabled = true; ctx.drawImage(off, 0, 0, g.W, g.H, 0, 0, g.W * g.res, g.H * g.res); ctx.restore();
    }
    function frame(ctx, v, C, B) {
      B = B || BOX;
      ctx.strokeStyle = PG.rgba(C.line, 0.6); ctx.lineWidth = 1; ctx.beginPath();
      for (let a = Math.ceil(B.x0); a <= B.x1; a++) { ctx.moveTo(v.X(a), v.Y(B.y0)); ctx.lineTo(v.X(a), v.Y(B.y1)); }
      for (let a = Math.ceil(B.y0); a <= B.y1; a++) { ctx.moveTo(v.X(B.x0), v.Y(a)); ctx.lineTo(v.X(B.x1), v.Y(a)); }
      ctx.stroke();
      ctx.strokeStyle = C.line; ctx.strokeRect(v.X(B.x0), v.Y(B.y1), v.X(B.x1) - v.X(B.x0), v.Y(B.y0) - v.Y(B.y1));
    }
    const dot = (ctx, v, x, r, fill, stroke) => { ctx.beginPath(); ctx.arc(v.X(x[0]), v.Y(x[1]), r, 0, 7); if (fill) { ctx.fillStyle = fill; ctx.fill(); } if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = 1.6; ctx.stroke(); } };
    const ring = (ctx, v, x, r, col) => { ctx.beginPath(); ctx.arc(v.X(x[0]), v.Y(x[1]), r, 0, 7); ctx.strokeStyle = col; ctx.lineWidth = 2.2; ctx.stroke(); };
    const curAb = () => sch.abar[curT(st.k)];
    const dataPos = i => (st.method === 'diff' && st.proc === 'fwd' && gen[i] ? gen[i].x : X[i]);

    /* ---------- the main plane ---------- */
    function draw() {
      if (!cvMain.visible()) return;
      const C = PG.col(), { f, v } = box(cvMain), ctx = f.ctx, m = st.method, sel = insp.active();
      ctx.fillStyle = C.surface; ctx.fillRect(0, 0, f.w, f.h);
      const playing = runner.playing();
      // backgrounds
      if (m === 'gan' && X.length) {
        const gT = PG.rgb(C.teal), gR = PG.rgb(C.rose), rs = playing ? 9 : 5;
        heat(ctx, v, `gan|${ganM.it}|${ganM.optG.t}|${rs}|${f.w}x${f.h}`, rs, (x, y) => ganM.d([x, y]), d => { const c = d > 0.5 ? gT : gR; return [c[0], c[1], c[2], Math.round(Math.min(1, Math.abs(d - 0.5) * 2) * 110)]; });
      } else if (m === 'kde' && X.length) {
        const pc = PG.rgb(C.orange);
        heat(ctx, v, `kde|${dataVer}|${st.h}|${f.w}x${f.h}`, 6, (x, y) => Math.exp(A.kdeLogDensity(X, st.h, [x, y])), (val, mx) => [pc[0], pc[1], pc[2], Math.round(150 * Math.pow(val / mx, 0.55))]);
      } else if (m === 'diff' && X.length) {
        const pc = PG.rgb(C.purple), hb = st.score === 'smooth' ? st.bw : 0, t = curT(st.k) === 0 && hb === 0 ? 1 : curT(st.k), rs = playing ? 10 : 7;   // the exact density at t = 0 is a set of spikes: show t = 1
        heat(ctx, v, `pt|${dataVer}|${t}|${st.T}|${st.sched}|${hb}|${rs}|${f.w}x${f.h}`, rs, (x, y) => Math.exp(A.mixLogDensity(X, sch.abar[t], hb, [x, y])), (val, mx) => [pc[0], pc[1], pc[2], Math.round(95 * Math.pow(val / mx, 0.5))]);
      }
      frame(ctx, v, C);
      // the target samples, faint (in the forward process they are the moving particles)
      const faint = PG.rgba(C.slate, C.dark ? 0.55 : 0.4);
      if (!(m === 'diff' && st.proc === 'fwd')) X.forEach(x => dot(ctx, v, x, 2.3, faint));
      // method overlays
      if (m === 'gmm' && gmm) {
        gmm.means.forEach((mu, k) => {
          const col = C.P[k % 8];
          for (const kk of [1, 2]) { PG.ellipse(ctx, v, mu, gmm.covs[k], kk); ctx.strokeStyle = PG.rgba(col, kk === 1 ? 0.95 : 0.45); ctx.lineWidth = kk === 1 ? 2 : 1.2; ctx.stroke(); }
          const px = v.X(mu[0]), py = v.Y(mu[1]); ctx.beginPath(); ctx.moveTo(px - 5, py - 5); ctx.lineTo(px + 5, py + 5); ctx.moveTo(px + 5, py - 5); ctx.lineTo(px - 5, py + 5); ctx.strokeStyle = C.ink; ctx.lineWidth = 2.2; ctx.stroke();
        });
      }
      if (m === 'diff' && st.field && X.length && curAb() < 1) drawField(ctx, v, C);
      // generated samples
      if (m === 'gan' && st.arrows && X.length) gen.forEach((g, i) => { if (i % 2) return; const e = ganM.genGrad(g.x), s = 0.6 / Math.max(0.05, Math.hypot(e.grad[0], e.grad[1]) ** 0.5); const d = [-e.grad[0] * s * 0.25, -e.grad[1] * s * 0.25]; if (Math.hypot(d[0], d[1]) * v.sx < 3) return; PG.arrow(ctx, v.X(g.x[0]), v.Y(g.x[1]), v.X(g.x[0] + d[0]), v.Y(g.x[1] + d[1]), { color: PG.rgba(C.ink, 0.55), lw: 1.1, head: 4.5 }); });
      gen.forEach(g => {
        const col = m === 'gmm' ? C.P[g.comp % 8] : m === 'kde' ? C.orange : (m === 'gan' || m === 'vae') && g.z ? zcolor(g.z, C) : st.proc === 'fwd' ? C.slate : C.blue;
        dot(ctx, v, g.x, 3.1, col, PG.rgba(C.surface, 0.85));
      });
      // the selection
      if (sel) drawSelection(ctx, v, C, sel);
      if (latentPick && (m === 'vae' || m === 'gan')) { const x = m === 'vae' ? vaeM.decode(latentPick) : ganM.gen(latentPick); dot(ctx, v, x, 6, zcolor(latentPick, C), C.ink); PG.text(ctx, 'decoded z', v.X(x[0]) + 9, v.Y(x[1]) - 9, { C, size: 11, halo: true }); }
      // labels
      const lab = m === 'diff' ? `${st.proc === 'rev' ? 'Reverse' : 'Forward'} · t = ${curT(st.k)} / ${st.T} · √ᾱ = ${F(Math.sqrt(curAb()), 3)}` : m === 'gan' ? 'Background: D(x) (teal: "real", rose: "fake")' : m === 'kde' ? `KDE density, h = ${F(st.h, 3)}` : m === 'gmm' ? `K = ${gmm ? gmm.means.length : 0}, EM iteration ${gmmIt}` : `VAE samples${st.dnoise ? ' (decoder mean + noise)' : ' (decoder means)'}`;
      PG.text(ctx, lab, 10, 14, { C, size: 12, bold: true, halo: true });
      if (m === 'diff' && st.score === 'oracle' && st.proc === 'rev') PG.text(ctx, 'Exact oracle: the score of the training points themselves', 10, 31, { C, size: 11, halo: true, color: C.rose });
      if (!X.length) PG.text(ctx, st.target === 'draw' ? 'Choose Paint, then drag here to draw training points' : 'No training points', f.w / 2, f.h / 2, { C, align: 'center', size: 13, halo: true, color: C.ink2 });
      drawTop(); drawChart();
    }
    function drawField(ctx, v, C) {
      const ab = curAb(), mdl = scoreModel(), n = 17, pts = [];
      for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) { const x = [BOX.x0 + (i + 0.5) * (BOX.x1 - BOX.x0) / n, BOX.y0 + (j + 0.5) * (BOX.y1 - BOX.y0) / n]; pts.push([x, mdl.score(x, ab)]); }
      const mags = pts.map(p => Math.hypot(p[1][0], p[1][1])).sort((a, b) => a - b), ref = mags[Math.floor(0.9 * mags.length)] || 1, cell = (BOX.x1 - BOX.x0) / n;
      pts.forEach(([x, s]) => { const mg = Math.hypot(s[0], s[1]); if (!(mg > 0)) return; const len = 0.85 * cell * Math.min(1, mg / ref); PG.arrow(ctx, v.X(x[0]), v.Y(x[1]), v.X(x[0] + s[0] / mg * len), v.Y(x[1] + s[1] / mg * len), { color: PG.rgba(C.teal, 0.5 + 0.4 * Math.min(1, mg / ref)), lw: 1.3, head: 4.5 }); });
    }
    function drawSelection(ctx, v, C, sel) {
      const m = st.method;
      if (sel.kind === 'gen' && gen[sel.id]) {
        const g = gen[sel.id];
        if (m === 'kde') { const s = X[g.src]; if (s) { ctx.beginPath(); ctx.arc(v.X(s[0]), v.Y(s[1]), st.h * v.sx, 0, 7); ctx.strokeStyle = C.orange; ctx.setLineDash([4, 3]); ctx.lineWidth = 1.5; ctx.stroke(); ctx.setLineDash([]); PG.arrow(ctx, v.X(s[0]), v.Y(s[1]), v.X(g.x[0]), v.Y(g.x[1]), { color: C.ink, lw: 1.6, head: 6 }); ring(ctx, v, s, 5, C.ink); } }
        if (m === 'gmm' && gmm) { PG.ellipse(ctx, v, gmm.means[g.comp], gmm.covs[g.comp], 1); ctx.strokeStyle = C.ink; ctx.lineWidth = 2.5; ctx.stroke(); }
        if (m === 'gan') { const e = ganM.genGrad(g.x), s = 0.35 / Math.max(1e-9, Math.hypot(e.grad[0], e.grad[1])); PG.arrow(ctx, v.X(g.x[0]), v.Y(g.x[1]), v.X(g.x[0] - e.grad[0] * s), v.Y(g.x[1] - e.grad[1] * s), { color: C.ink, lw: 2.4, head: 8 }); }
        if (m === 'vae' && st.dnoise) { PG.arrow(ctx, v.X(g.mean[0]), v.Y(g.mean[1]), v.X(g.x[0]), v.Y(g.x[1]), { color: C.ink, lw: 1.4, head: 5 }); dot(ctx, v, g.mean, 3, null, C.ink); }
        ring(ctx, v, g.x, 7.5, C.ink);
      }
      if (sel.kind === 'part' && res) drawPath(ctx, v, C, res, sel.id, C.blue);
      if (sel.kind === 'data' && X[sel.id]) {
        const x = X[sel.id];
        if (m === 'kde') { ctx.beginPath(); ctx.arc(v.X(x[0]), v.Y(x[1]), st.h * v.sx, 0, 7); ctx.arc(v.X(x[0]), v.Y(x[1]), 2 * st.h * v.sx, 0, 7); ctx.strokeStyle = C.orange; ctx.lineWidth = 1.4; ctx.stroke(); }
        if (m === 'vae') { const e = vaeExplain(x, sel.id); dot(ctx, v, e.xh, 4, C.purple, C.ink); PG.arrow(ctx, v.X(x[0]), v.Y(x[1]), v.X(e.xh[0]), v.Y(e.xh[1]), { color: C.purple, lw: 1.8, head: 6 }); }
        if (m === 'diff' && st.proc === 'fwd') { const xt = dataPos(sel.id); ctx.beginPath(); ctx.moveTo(v.X(x[0]), v.Y(x[1])); ctx.lineTo(v.X(xt[0]), v.Y(xt[1])); ctx.strokeStyle = C.ink; ctx.setLineDash([4, 3]); ctx.lineWidth = 1.4; ctx.stroke(); ctx.setLineDash([]); dot(ctx, v, x, 3.5, C.ink); ring(ctx, v, xt, 7.5, C.ink); }
        else ring(ctx, v, x, 7, C.ink);
      }
      if (sel.kind === 'comp' && gmm && gmm.means[sel.id]) { for (const kk of [1, 2]) { PG.ellipse(ctx, v, gmm.means[sel.id], gmm.covs[sel.id], kk); ctx.strokeStyle = C.ink; ctx.lineWidth = 3 - kk; ctx.stroke(); } }
      if (sel.kind === 'q') {
        const px = v.X(sel.x[0]), py = v.Y(sel.x[1]);
        if (m === 'diff' && curAb() < 1 && X.length) { const s = scoreModel().score(sel.x, curAb()), mg = Math.hypot(s[0], s[1]) || 1; PG.arrow(ctx, px, py, v.X(sel.x[0] + s[0] / mg * 0.4), v.Y(sel.x[1] + s[1] / mg * 0.4), { color: C.teal, lw: 2.6, head: 8 }); if (st.score !== 'net') { const e = A.mixScore(X, curAb(), st.score === 'smooth' ? st.bw : 0, sel.x); dot(ctx, v, e.mean0, 4, C.teal, C.ink); } }
        if (m === 'gan') { const e = ganM.genGrad(sel.x), s = 0.35 / Math.max(1e-9, Math.hypot(e.grad[0], e.grad[1])); PG.arrow(ctx, px, py, v.X(sel.x[0] - e.grad[0] * s), v.Y(sel.x[1] - e.grad[1] * s), { color: C.ink, lw: 2.2, head: 7 }); }
        ctx.beginPath(); ctx.arc(px, py, 8, 0, 7); ctx.fillStyle = PG.rgba(C.surface, 0.8); ctx.fill(); ctx.strokeStyle = C.purple; ctx.lineWidth = 2.2; ctx.stroke();
        PG.text(ctx, '?', px, py + 0.5, { C, bold: true, size: 11, align: 'center', color: C.purple });
      }
    }
    // the whole reverse path of one particle, with its score arrows; the current step is ringed
    function drawPath(ctx, v, C, R, i, col) {
      if (!R || !R.path[0][i]) return;
      ctx.beginPath(); R.path.forEach((p, k) => { const x = p[i]; k ? ctx.lineTo(v.X(x[0]), v.Y(x[1])) : ctx.moveTo(v.X(x[0]), v.Y(x[1])); });
      ctx.strokeStyle = PG.rgba(C.ink, 0.75); ctx.lineWidth = 1.6; ctx.stroke();
      const mx = Math.max(1e-9, ...R.eps.map((E, k) => Math.hypot(E[i][0], E[i][1]) / Math.sqrt(1 - R.coef[k].abT) * (1 - R.coef[k].abT)));
      R.path.forEach((p, k) => {
        const x = p[i]; dot(ctx, v, x, 2.2, PG.mix(C.slate, col, k / Math.max(1, R.path.length - 1)));
        if (k < R.eps.length) { const c = R.coef[k], e = R.eps[k][i], s = [-e[0] / Math.sqrt(1 - c.abT), -e[1] / Math.sqrt(1 - c.abT)], len = (1 - c.abT) * 0.45 / mx; if (R.path.length <= 60 || k % Math.ceil(R.path.length / 60) === 0) PG.arrow(ctx, v.X(x[0]), v.Y(x[1]), v.X(x[0] + s[0] * len), v.Y(x[1] + s[1] * len), { color: PG.rgba(C.teal, 0.85), lw: 1.2, head: 4 }); }
      });
      const kk = R === res ? Math.min(st.k, R.path.length - 1) : Math.round(st.k / Math.max(1, res.path.length - 1) * (R.path.length - 1));
      ring(ctx, v, R.path[kk][i], 7.5, C.ink);
      dot(ctx, v, R.path[0][i], 3.5, null, C.ink2);
    }

    /* ---------- the linked view (top right) ---------- */
    function drawTop() {
      if (!cvTop.visible()) return;
      const C = PG.col(), m = st.method, sel = insp.active();
      const latent = m === 'gan' || m === 'vae';
      const { f, v } = box(cvTop, latent ? ZBOX : BOX), ctx = f.ctx;
      ctx.fillStyle = C.surface; ctx.fillRect(0, 0, f.w, f.h);
      let cap = '';
      if (m === 'gmm') {
        cap = 'Soft assignments (E step)';
        frame(ctx, v, C);
        if (gmm) {
          const R = A.gmmLogResp(X, gmm), pal = C.P.map(PG.rgb);
          X.forEach((x, i) => { const rr = R[i].l.map(Math.exp), c = [0, 0, 0]; rr.forEach((p, k) => { const q = pal[k % 8]; c[0] += p * q[0]; c[1] += p * q[1]; c[2] += p * q[2]; }); dot(ctx, v, x, 3.2, `rgb(${c.map(Math.round).join(',')})`, PG.rgba(C.ink, 0.25)); });
        }
        if (sel && sel.kind === 'data' && X[sel.id]) ring(ctx, v, X[sel.id], 7, C.ink);
      } else if (m === 'kde') {
        cap = 'One kernel of width h per point';
        frame(ctx, v, C);
        ctx.strokeStyle = PG.rgba(C.orange, 0.35); ctx.lineWidth = 1;
        X.forEach((x, i) => { if (i % 3) return; ctx.beginPath(); ctx.arc(v.X(x[0]), v.Y(x[1]), st.h * v.sx, 0, 7); ctx.stroke(); });
        X.forEach(x => dot(ctx, v, x, 2, C.ink2));
        if (sel && sel.kind === 'data' && X[sel.id]) ring(ctx, v, X[sel.id], 7, C.ink);
      } else if (latent) {
        cap = m === 'vae' ? 'Latent z · dark: encoder means · click to decode' : 'Latent z · click to map one z';
        frame(ctx, v, C, ZBOX);
        for (const r of [1, 2]) { ctx.beginPath(); ctx.arc(v.X(0), v.Y(0), r * v.sx, 0, 7); ctx.strokeStyle = PG.rgba(C.ink2, 0.5); ctx.setLineDash([4, 4]); ctx.lineWidth = 1; ctx.stroke(); ctx.setLineDash([]); }
        if (m === 'vae') {
          gen.forEach(g => dot(ctx, v, g.z, 2, zcolor(g.z, C)));
          X.forEach(x => { const e = vaeM.encode(x); dot(ctx, v, e.mu, 2.2, PG.rgba(C.ink, 0.6)); });
          if (sel && (sel.kind === 'data' || (sel.kind === 'q'))) { const x = sel.kind === 'data' ? X[sel.id] : sel.x; if (x) { const e = vaeExplain(x, sel.kind === 'data' ? sel.id : 0); ctx.beginPath(); ctx.ellipse(v.X(e.mu[0]), v.Y(e.mu[1]), Math.max(1, e.sd[0] * v.sx), Math.max(1, e.sd[1] * v.sx), 0, 0, 7); ctx.strokeStyle = C.ink; ctx.lineWidth = 1.6; ctx.stroke(); dot(ctx, v, e.z, 4, C.purple, C.ink); } }
          if (sel && sel.kind === 'gen' && gen[sel.id]) ring(ctx, v, gen[sel.id].z, 7, C.ink);
        } else {
          gen.forEach(g => dot(ctx, v, g.z, 2.8, zcolor(g.z, C)));
          if (sel && sel.kind === 'gen' && gen[sel.id]) ring(ctx, v, gen[sel.id].z, 7, C.ink);
        }
        if (latentPick) { dot(ctx, v, latentPick, 5.5, zcolor(latentPick, C), C.ink); }
      } else {   // diffusion
        frame(ctx, v, C);
        if (st.proc === 'rev' && resB) {
          const kb = Math.round(st.k / Math.max(1, res.path.length - 1) * (resB.path.length - 1));
          cap = st.cmp === 'sampler' ? `${resB.sampler === 'ddim' ? 'DDIM' : 'DDPM'}, same start` : `${resB.ts.length - 1} steps, same start`;
          X.forEach(x => dot(ctx, v, x, 1.8, PG.rgba(C.slate, 0.4)));
          resB.path[kb].forEach(x => dot(ctx, v, x, 2.6, C.orange, PG.rgba(C.surface, 0.8)));
          if (sel && sel.kind === 'part') drawPath(ctx, v, C, resB, sel.id, C.orange);
          const EB = kb === resB.path.length - 1 && Xe.length ? A.energy(resB.final, Xe) : NaN;
          PG.text(ctx, `t = ${resB.ts[kb]}${isFinite(EB) ? ` · energy ${F(EB, 4)}` : ''}`, f.w - 8, f.h - 12, { C, size: 11, align: 'right', bold: true, halo: true });
        } else {
          cap = 'Denoiser\'s guess x̂₀';
          X.forEach(x => dot(ctx, v, x, 1.8, PG.rgba(C.slate, 0.4)));
          const x0 = denoised();
          x0.forEach(x => { if (Math.abs(x[0]) < 4 && Math.abs(x[1]) < 4) dot(ctx, v, x, 2.6, C.green, PG.rgba(C.surface, 0.8)); });
          if (sel && (sel.kind === 'part' || sel.kind === 'data') && x0[sel.id]) ring(ctx, v, x0[sel.id], 7, C.ink);
        }
      }
      if (!X.length) PG.text(ctx, 'No training points', f.w / 2, f.h / 2, { C, align: 'center', size: 12, halo: true, color: C.ink2 });
      if (capTop.textContent !== cap) capTop.textContent = cap;
    }
    // x0^ = (x_t - sqrt(1 - abar) eps^) / sqrt(abar) for each particle at the current step
    function denoised() {
      if (st.method !== 'diff' || !X.length) return [];
      if (st.proc === 'rev') { if (!res) return []; const k = Math.min(st.k, res.x0s.length - 1); return st.k >= res.x0s.length ? res.path[res.path.length - 1] : res.x0s[k]; }
      const ab = curAb(); if (ab >= 1) return X;
      const mdl = scoreModel();
      return gen.map(g => { const e = mdl.eps(g.x, ab); return [(g.x[0] - Math.sqrt(1 - ab) * e[0]) / Math.sqrt(ab), (g.x[1] - Math.sqrt(1 - ab) * e[1]) / Math.sqrt(ab)]; });
    }

    /* ---------- charts (bottom right) ---------- */
    function plot(ctx, C, bx, o) {
      const { x, y, w, h } = bx, pl = 34, pb = 18, pt = 8, pr = 8, X0 = x + pl, X1 = x + w - pr, Y0 = y + h - pb, Y1 = y + pt;
      const xs = o.series.flatMap(s => s.d.map(p => p[0])), ys = o.series.flatMap(s => s.d.map(p => p[1])).filter(isFinite);
      const xmin = o.xmin != null ? o.xmin : Math.min(...xs), xmax = o.xmax != null ? o.xmax : Math.max(...xs);
      let ymin = o.ymin != null ? o.ymin : Math.min(...ys), ymax = o.ymax != null ? o.ymax : Math.max(...ys);
      if (!isFinite(ymin) || !isFinite(ymax)) { ymin = 0; ymax = 1; }
      if (ymax - ymin < 1e-9) { ymax += 0.5; ymin -= 0.5; }
      const lx = v => (o.logx ? Math.log(v) : v), px = v => X0 + (lx(v) - lx(xmin)) / Math.max(1e-12, lx(xmax) - lx(xmin)) * (X1 - X0), py = v => Y0 - (v - ymin) / (ymax - ymin) * (Y0 - Y1);
      ctx.strokeStyle = C.line; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(X0, Y1); ctx.lineTo(X0, Y0); ctx.lineTo(X1, Y0); ctx.stroke();
      (o.hlines || []).forEach(([v, col, lab]) => { if (v < ymin || v > ymax) return; ctx.strokeStyle = col; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(X0, py(v)); ctx.lineTo(X1, py(v)); ctx.stroke(); ctx.setLineDash([]); if (lab) PG.text(ctx, lab, X1 - 2, py(v) - 6, { C, size: 9.5, align: 'right', color: col }); });
      o.series.forEach(s => { ctx.beginPath(); let on = false; s.d.forEach(p => { if (!isFinite(p[1])) return; const X_ = px(p[0]), Y_ = py(Math.max(ymin, Math.min(ymax, p[1]))); on ? ctx.lineTo(X_, Y_) : ctx.moveTo(X_, Y_); on = true; }); ctx.strokeStyle = s.color; ctx.lineWidth = s.lw || 1.8; ctx.setLineDash(s.dash || []); ctx.stroke(); ctx.setLineDash([]); });
      (o.marks || []).forEach(([v, col]) => { ctx.strokeStyle = col; ctx.lineWidth = 1.6; ctx.beginPath(); ctx.moveTo(px(v), Y1); ctx.lineTo(px(v), Y0); ctx.stroke(); });
      (o.ticks || []).forEach(v => { ctx.strokeStyle = C.ink2; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(px(v), Y0); ctx.lineTo(px(v), Y0 + 3); ctx.stroke(); });
      PG.text(ctx, F(ymax, 2), X0 - 3, Y1 + 3, { C, size: 9.5, align: 'right', color: C.ink2 }); PG.text(ctx, F(ymin, 2), X0 - 3, Y0 - 3, { C, size: 9.5, align: 'right', color: C.ink2 });
      PG.text(ctx, o.xlab || '', (X0 + X1) / 2, Y0 + 11, { C, size: 9.5, align: 'center', color: C.ink2 });
      PG.text(ctx, o.left || '', X0 + 2, Y0 + 11, { C, size: 9.5, color: C.ink2 }); PG.text(ctx, o.right || '', X1, Y0 + 11, { C, size: 9.5, align: 'right', color: C.ink2 });
      let lx0 = X0 + 6; (o.series).forEach(s => { if (!s.name) return; PG.text(ctx, s.name, lx0, Y1 + 6, { C, size: 10, color: s.color, bold: true }); ctx.font = `700 10px ${C.font}`; lx0 += ctx.measureText(s.name).width + 10; });
    }
    const smooth = (a, k) => { const out = []; let s = a.length ? a[0] : 0; a.forEach((v, i) => { s = i ? k * s + (1 - k) * v : v; out.push(s); }); return out; };
    const thin = (h, key, n) => { const step = Math.max(1, Math.floor(h.length / (n || 300))), sm = smooth(h.map(e => e[key]), 0.95), out = []; for (let i = 0; i < h.length; i += step) out.push([h[i].it, sm[i]]); return out; };
    function drawChart() {
      if (!cvBot.visible()) return;
      const C = PG.col(), f = cvBot.fit(), ctx = f.ctx, m = st.method, W = f.w, H = f.h, top = 18;
      ctx.fillStyle = C.surface; ctx.fillRect(0, 0, W, H);
      const bx = { x: 0, y: top, w: W, h: H - top };
      let cap = '';
      if (m === 'gmm') {
        cap = 'Log-likelihood per EM iteration';
        if (gmmLL.length) plot(ctx, C, bx, { series: [{ d: gmmLL.map((v, i) => [i, v]), color: C.blue, name: 'log-likelihood / point' }], xlab: 'EM iteration', left: '0', right: String(gmmLL.length - 1), xmin: 0, xmax: Math.max(1, gmmLL.length - 1) });
      } else if (m === 'kde') {
        cap = 'Energy distance vs h';
        if (!kdeCurve && X.length) { const hs = []; for (let i = 0; i <= 18; i++) hs.push(0.01 * Math.pow(80, i / 18)); kdeCurve = hs.map(h => [h, A.energy(A.kdeSample(X, h, bank).map(s => s.x), Xe)]); }
        if (kdeCurve) plot(ctx, C, bx, { series: [{ d: kdeCurve, color: C.orange, name: 'energy distance' }], logx: true, xlab: 'bandwidth h (log scale)', left: '0.01', right: '0.8', marks: [[st.h, C.ink]], ymin: 0, hlines: isFinite(Eref) ? [[Eref, C.ink2, 'fresh target sample']] : [] });
      } else if (m === 'gan') {
        cap = 'Losses (dashed: equilibrium)';
        if (ganM.hist.length > 1) plot(ctx, C, bx, { series: [{ d: thin(ganM.hist, 'lossD'), color: C.teal, name: 'D loss' }, { d: thin(ganM.hist, 'lossG'), color: C.rose, name: 'G loss' }], xlab: 'discriminator step', ymin: st.loss === 'mm' ? -2 : 0, ymax: st.loss === 'mm' ? 2 : 3, hlines: [[Math.log(4), C.teal, 'log 4'], [st.loss === 'mm' ? -Math.log(2) : Math.log(2), C.rose, st.loss === 'mm' ? '−log 2' : 'log 2']] });
        else PG.text(ctx, 'Press Train to start', W / 2, H / 2, { C, align: 'center', color: C.ink2 });
      } else if (m === 'vae') {
        cap = 'Reconstruction, KL, −ELBO';
        if (vaeM.hist.length > 1) { const nelbo = vaeM.hist.map(e => ({ it: e.it, v: -e.elbo })); const ser = [{ d: thin(vaeM.hist, 'rec'), color: C.blue, name: 'reconstruction' }, { d: thin(vaeM.hist, 'kl'), color: C.gold, name: 'KL' }, { d: thin(nelbo, 'v'), color: C.purple, name: '−ELBO' }]; const tail = ser.flatMap(q => q.d.slice(Math.floor(q.d.length * 0.3)).map(p => p[1])); plot(ctx, C, bx, { series: ser, xlab: 'training step', ymin: Math.min(0, ...tail), ymax: Math.max(1, 1.15 * Math.max(...tail)) }); }
        else PG.text(ctx, 'Press Train to start', W / 2, H / 2, { C, align: 'center', color: C.ink2 });
      } else {
        const split = st.score === 'net' && W > 260, b1 = split ? { x: 0, y: top, w: W * 0.55, h: H - top } : bx;
        cap = split ? 'Schedule · training loss' : 'Noise schedule';
        const d1 = [], d2 = [], d3 = [], bm = Math.max(...sch.beta);
        for (let t = 0; t <= st.T; t++) { d1.push([t, Math.sqrt(sch.abar[t])]); d2.push([t, Math.sqrt(1 - sch.abar[t])]); d3.push([t, sch.beta[t] / bm]); }
        plot(ctx, C, b1, { series: [{ d: d1, color: C.blue, name: '√ᾱ' }, { d: d2, color: C.orange, name: '√(1−ᾱ)' }, { d: d3, color: C.slate, dash: [3, 3], lw: 1.2, name: 'β / max β' }], xmin: 0, xmax: st.T, ymin: 0, ymax: 1, xlab: 't', left: '0', right: String(st.T), marks: [[curT(st.k), C.ink]], ticks: st.proc === 'rev' && res && res.ts.length <= 60 ? res.ts : [] });
        if (split) { const b2 = { x: W * 0.55, y: top, w: W * 0.45, h: H - top }; if (netM && netM.hist.length > 1) plot(ctx, C, b2, { series: [{ d: thin(netM.hist, 'loss'), color: C.green, name: 'loss' }], ymin: 0, xlab: 'training step', hlines: [[2, C.ink2, 'guess 0']] }); else PG.text(ctx, 'not trained yet', W * 0.77, H / 2, { C, align: 'center', size: 11, color: C.ink2 }); }
      }
      if (capBot.textContent !== cap) capBot.textContent = cap;
    }

    /* ---------- pointer ---------- */
    const hitMain = p => {
      const { v } = box(cvMain), m = st.method; let best = null, bd = 9;
      const consider = (kind, id, x) => { if (!x) return; const d = Math.hypot(v.X(x[0]) - p.x, v.Y(x[1]) - p.y); if (d < bd) { bd = d; best = { kind, id }; } };
      if (m === 'gmm' && gmm) gmm.means.forEach((mu, k) => consider('comp', k, mu));
      if (best) return best;
      if (m === 'diff' && st.proc === 'fwd') X.forEach((_, i) => consider('data', i, dataPos(i)));
      else { gen.forEach((g, i) => consider(m === 'diff' ? 'part' : 'gen', i, g.x)); bd = Math.min(bd, best ? bd - 1.5 : 9); X.forEach((x, i) => consider('data', i, x)); }
      return best;
    };
    const toData = (c, p, B) => { const { v } = box(c, B); return [v.ix(p.x), v.iy(p.y)]; };
    const inBox = (x, B) => x[0] >= B.x0 && x[0] <= B.x1 && x[1] >= B.y0 && x[1] <= B.y1;
    function paintAt(p) {
      const x = toData(cvMain, p);
      if (!inBox(x, BOX)) return;
      if (st.mode === 'paint') {
        if (lastPaint && Math.hypot(x[0] - lastPaint[0], x[1] - lastPaint[1]) < 0.05) return;
        lastPaint = x; X.push([x[0] + 0.03 * paintR.normal(), x[1] + 0.03 * paintR.normal()]);
      } else { const { v } = box(cvMain); X = X.filter(t => Math.hypot(v.X(t[0]) - p.x, v.Y(t[1]) - p.y) > 12); }
      draw();
    }
    const offs = [];
    offs.push(PG.pointer(cvMain.el, {
      down: p => { if (st.mode === 'inspect' || st.target !== 'draw') return false; runner.stop(); ptDrag = true; lastPaint = null; paintAt(p); return true; },
      drag: p => { if (ptDrag) paintAt(p); },
      up: () => { if (ptDrag) { ptDrag = false; dataChanged(false); } },
      click: p => {
        if (st.mode !== 'inspect' && st.target === 'draw') return;
        const h = hitMain(p), x = toData(cvMain, p);
        if (h) insp.toggle(h); else if (inBox(x, BOX)) insp.toggle({ kind: 'q', id: x.map(a => a.toFixed(3)).join(','), x });
        draw();
      },
      hover: p => { if (st.mode !== 'inspect' && st.target === 'draw') { cvMain.el.style.cursor = 'crosshair'; return; } const h = hitMain(p), x = toData(cvMain, p); cvMain.el.style.cursor = h ? 'pointer' : 'crosshair'; insp.hover(h || (inBox(x, BOX) ? { kind: 'q', id: x.map(a => a.toFixed(2)).join(','), x } : null)); if (!insp.pinned) drawSoon(); },
      leave: () => { insp.hover(null); drawSoon(); }
    }));
    const hitTop = p => {
      const m = st.method;
      if (m === 'gan' || m === 'vae') { const z = toData(cvTop, p, ZBOX); return inBox(z, ZBOX) ? { kind: 'z', id: z.map(a => a.toFixed(3)).join(','), z } : null; }
      const { v } = box(cvTop); let best = null, bd = 9;
      const pts = m === 'diff' ? (st.proc === 'rev' && resB ? resB.path[Math.round(st.k / Math.max(1, res.path.length - 1) * (resB.path.length - 1))] : denoised()) : X;
      pts.forEach((x, i) => { const d = Math.hypot(v.X(x[0]) - p.x, v.Y(x[1]) - p.y); if (d < bd) { bd = d; best = i; } });
      if (best == null) { const x = toData(cvTop, p); return m === 'kde' && inBox(x, BOX) ? { kind: 'q', id: x.map(a => a.toFixed(3)).join(','), x } : null; }
      return { kind: m === 'diff' ? (st.proc === 'rev' ? 'part' : 'data') : 'data', id: best };
    };
    offs.push(PG.pointer(cvTop.el, {
      click: p => { const h = hitTop(p); if (h && h.kind === 'z') { latentPick = h.z; insp.pin(h); } else if (h) insp.toggle(h); draw(); },
      hover: p => { const h = hitTop(p); cvTop.el.style.cursor = h ? 'pointer' : 'default'; insp.hover(h); if (!insp.pinned) drawSoon(); },
      leave: () => { insp.hover(null); drawSoon(); }
    }));
    cvMain.el.addEventListener('keydown', e => {
      if (st.method === 'diff' && (e.key === 'ArrowLeft' || e.key === 'ArrowRight')) { e.preventDefault(); runner.stop(); const end = st.proc === 'rev' ? (res ? res.ts.length - 1 : 0) : st.T; st.k = M.clamp(st.k + (e.key === 'ArrowRight' ? 1 : -1), 0, end); kf = st.k; if (sScrub) sScrub.set(st.k, true); update(true); }
      else if (e.key === 'Enter' && gen.length) { e.preventDefault(); insp.pin({ kind: st.method === 'diff' ? (st.proc === 'rev' ? 'part' : 'data') : 'gen', id: 0 }); draw(); }
    });
    let dsoon = 0;
    const drawSoon = () => { cancelAnimationFrame(dsoon); dsoon = requestAnimationFrame(draw); };
    function update(refresh) { computeGen(); metrics(); draw(); runInfo(); save(); if (refresh) insp.refresh(); }

    /* ---------- Inspector ---------- */
    const sw = c => `<span class="gn-sw" style="--c:${c}"></span>`;
    const bar = (q, c) => `<span class="gn-bar" style="--c:${c};width:${(Math.max(0, Math.min(1, q)) * 5).toFixed(2)}em"></span>${q.toFixed(3)}`;
    const METRIC_FOOT = 'Energy distance (lower is better): \\(E=2\\,\\overline{\\lVert x-y\\rVert}-\\overline{\\lVert x-x\'\\rVert}-\\overline{\\lVert y-y\'\\rVert}\\), averages over all pairs of generated samples x and fresh target samples y; it is 0 only when the two distributions match. Ring modes: a sample belongs to the nearest of the 8 centers when within 3σ; a mode counts as covered when it holds at least 2% of the samples.';
    function vaeExplain(x, i) { const r = M.rng(5000 + (i || 0)), eps = [r.normal(), r.normal()]; const e = vaeM.lossAt(x, eps, false); e.eps = eps; return e; }
    const IDLE = {
      gmm: () => ({ body: '<p>A Gaussian mixture says each point comes from one of K Gaussians (component k with probability π<sub>k</sub>). Expectation-maximization (EM) fits it: the E step computes how much each component "owns" each point (the right panel), the M step refits each Gaussian to the points it owns. Each iteration can only raise the likelihood (the chart).</p><p>To sample: pick a component with probability π<sub>k</sub>, then draw from its Gaussian. Click an ellipse center, a sample or a training point.</p>', tex: ['\\max_{\\pi,\\mu,\\Sigma}\\ \\frac1n\\sum_i\\log\\sum_k\\pi_k\\,\\mathcal N(x_i;\\mu_k,\\Sigma_k)', 'r_{ik}=\\frac{\\pi_k\\,\\mathcal N(x_i;\\mu_k,\\Sigma_k)}{\\sum_j\\pi_j\\,\\mathcal N(x_i;\\mu_j,\\Sigma_j)}', 'N_k=\\sum_i r_{ik},\\ \\ \\pi_k=\\frac{N_k}{n},\\ \\ \\mu_k=\\frac{1}{N_k}\\sum_i r_{ik}x_i,\\ \\ \\Sigma_k=\\frac{1}{N_k}\\sum_i r_{ik}(x_i-\\mu_k)(x_i-\\mu_k)^\\top'] }),
      kde: () => ({ body: '<p>A kernel density estimate (KDE) puts a small Gaussian bump of width h on every training point and averages them. Sampling is simple: pick a training point at random, then add Gaussian noise of standard deviation h. Small h copies the training points; large h blurs the shape away. The chart scores every h.</p>', tex: ['\\hat p(x)=\\frac1n\\sum_{i=1}^n\\mathcal N(x;\\,x_i,\\,h^2I)', 'x=x_J+h\\,z,\\quad J\\sim\\text{Uniform}\\{1..n\\},\\ z\\sim\\mathcal N(0,I)', '\\operatorname{Cov}[x]=\\operatorname{Cov}[x_J]+h^2I'] }),
      gan: () => ({ body: '<p>A generative adversarial network (GAN) has two small neural networks. The generator G turns noise z into a point; the discriminator D guesses the probability that a point is real. D trains to tell them apart; G trains to fool D. The background shows D(x); the arrows show where each fake point is pushed (minus the gradient of the generator loss).</p><p>Watch for mode collapse: the generator may cover only some of the ring\'s modes, or hop from one to another.</p>', tex: ['\\min_G\\max_D\\ \\mathbb E_{x}\\big[\\log D(x)\\big]+\\mathbb E_{z}\\big[\\log(1-D(G(z)))\\big]', 'L_D=-\\log D(x)-\\log\\big(1-D(G(z))\\big),\\qquad L_G^{\\text{NS}}=-\\log D(G(z))'] }),
      vae: () => ({ body: '<p>A variational autoencoder (VAE) has an encoder that maps a point to a Gaussian in a 2-D latent space (mean μ, standard deviation σ) and a decoder that maps a latent z back to a point. Training maximizes the evidence lower bound (ELBO): reconstruct well, but keep each encoder Gaussian close to the prior N(0, I), measured by the Kullback-Leibler (KL) divergence. β weights the KL term. To generate, draw z from the prior and decode it.</p>', tex: ['\\text{ELBO}=\\mathbb E_{q(z\\mid x)}\\big[\\log p(x\\mid z)\\big]-\\mathrm{KL}\\big(q(z\\mid x)\\,\\Vert\\,\\mathcal N(0,I)\\big)', 'z=\\mu+\\sigma\\odot\\varepsilon,\\ \\varepsilon\\sim\\mathcal N(0,I)\\quad\\text{(reparameterization)}', 'L=\\frac{\\lVert x-\\hat x\\rVert^2}{2\\sigma_x^2}+\\beta\\cdot\\tfrac12\\sum_j\\big(\\mu_j^2+\\sigma_j^2-1-\\log\\sigma_j^2\\big)'] }),
      diff: () => ({ body: `<p>Diffusion destroys data step by step with Gaussian noise (the forward process), then learns to undo it (the reverse process). Each reverse step needs the noise estimate ε̂, equivalently the score ∇ log p<sub>t</sub>(x) (the arrows). This lab uses the ${SCORE[st.score]}.</p>`
        + (st.score === 'oracle' ? '<p class="gn-warn">The exact oracle is the score of the training points themselves (a mixture of Gaussians, one per point). It is the exact minimizer of the denoising loss below on the training set, so it reproduces the training set: many samples land on near copies of training points (the Copies tile). That is memorization, not generalization.</p>' : st.score === 'smooth' ? '<p>The smoothed oracle blurs every training point by a Gaussian first, which is what a network that cannot fit every point exactly tends to learn. Its samples spread between the training points.</p>' : '<p>The network ε<sub>θ</sub>(x<sub>t</sub>, t) is a small multilayer perceptron trained live to predict the added noise. It sees the noise level √(1−ᾱ<sub>t</sub>), which is a function of t, so it works for any schedule.</p>')
        + '<p>Two samplers: DDPM (denoising diffusion probabilistic model) adds fresh noise σ<sub>t</sub>z at every step; DDIM (denoising diffusion implicit model, η = 0) adds none, so the same starting noise always gives the same sample. DDIM is a step of the probability-flow ordinary differential equation (ODE).</p><p>Pin a particle to follow its whole path; drag the step slider to scrub time.</p>',
        tex: ['q(x_t\\mid x_0)=\\mathcal N\\big(\\sqrt{\\bar\\alpha_t}\\,x_0,\\ (1-\\bar\\alpha_t)I\\big),\\quad \\bar\\alpha_t=\\prod_{s\\le t}(1-\\beta_s)', '\\text{DDPM: } x_{t-1}=\\frac{1}{\\sqrt{\\alpha_t}}\\Big(x_t-\\frac{\\beta_t}{\\sqrt{1-\\bar\\alpha_t}}\\hat\\varepsilon\\Big)+\\sigma_t z,\\quad \\sigma_t^2=\\tilde\\beta_t=\\frac{1-\\bar\\alpha_{t-1}}{1-\\bar\\alpha_t}\\beta_t', '\\text{DDIM: } x_{t-1}=\\sqrt{\\bar\\alpha_{t-1}}\\,\\hat x_0+\\sqrt{1-\\bar\\alpha_{t-1}}\\,\\hat\\varepsilon,\\quad \\hat x_0=\\frac{x_t-\\sqrt{1-\\bar\\alpha_t}\\,\\hat\\varepsilon}{\\sqrt{\\bar\\alpha_t}}', '\\nabla\\log p_t(x)=-\\frac{\\hat\\varepsilon}{\\sqrt{1-\\bar\\alpha_t}}', 'L(\\theta)=\\mathbb E_{x_0,t,\\varepsilon}\\big\\lVert\\varepsilon-\\varepsilon_\\theta(\\sqrt{\\bar\\alpha_t}x_0+\\sqrt{1-\\bar\\alpha_t}\\,\\varepsilon,\\,t)\\big\\rVert^2'].concat(st.score === 'net' ? [] : ['p_t(x)=\\frac1N\\sum_i\\mathcal N\\big(x;\\sqrt{\\bar\\alpha_t}\\mu_i,\\ (\\bar\\alpha_t h^2+1-\\bar\\alpha_t)I\\big)' + (st.score === 'oracle' ? ',\\ h=0' : `,\\ h=${T.n(st.bw, 3)}`)]) })
    };
    function cardGMM(sel, C) {
      if (!gmm) return { title: 'No mixture yet', body: '<p>Add at least two training points.</p>' };
      if (sel.kind === 'comp') {
        if (!gmm.means[sel.id]) return { title: 'That component is gone', body: '<p>K changed. Click another ellipse center.</p>' };
        const k = sel.id, R = A.gmmLogResp(X, gmm), Nk = R.reduce((s, r) => s + Math.exp(r.l[k]), 0), S = gmm.covs[k];
        return { kicker: 'Mixture component ' + (k + 1), color: C.P[k % 8], title: `Weight π = ${F(gmm.weights[k], 3)}`, body: `<p>This Gaussian owns ${F(Nk, 1)} of the ${X.length} training points (the sum of its responsibilities). The M step sets its weight, mean and covariance from those soft counts.</p>`, tex: [`\\pi_{${k + 1}}=\\frac{N_k}{n}=\\frac{${T.n(Nk, 2)}}{${X.length}}=${T.n(gmm.weights[k], 3)}`, `\\mu_{${k + 1}}=${tv(gmm.means[k])},\\quad \\Sigma_{${k + 1}}=${T.mat(S, 3)}`], rows: [['standard deviations', `${F(Math.sqrt(S[0][0]), 3)}, ${F(Math.sqrt(S[1][1]), 3)}`], ['correlation', F(S[0][1] / Math.sqrt(S[0][0] * S[1][1]), 3)]] };
      }
      const x = sel.kind === 'gen' ? gen[sel.id] && gen[sel.id].x : sel.kind === 'data' ? X[sel.id] : sel.x;
      if (!x) return null;
      const e = A.gmmExplain(gmm, x), rows = e.resp.map((r, k) => [r, k]).sort((a, b) => b[0] - a[0]).slice(0, 5).map(([r, k]) => [`${sw(C.P[k % 8])}component ${k + 1}`, bar(r, C.P[k % 8])]);
      if (sel.kind === 'gen') {
        const g = gen[sel.id], k = g.comp, b = bank[sel.id], Lc = A.chol2(gmm.covs[k]);
        return { kicker: 'Generated sample #' + sel.id, color: C.P[k % 8], title: `Drawn from component ${k + 1}`, body: `<p>Its uniform number u = ${F(b.u, 3)} fell in component ${k + 1}'s slice of the cumulative weights, so it was drawn from that Gaussian: the mean plus the Cholesky factor L (with LLᵀ = Σ) times standard normal noise z.</p>`, tex: [`x=\\mu_{${k + 1}}+L_{${k + 1}}z=${tv(gmm.means[k])}+${T.mat(Lc, 3)}${tv(b.z, 2)}=${tv(g.x)}`], rows: [['responsibilities at this x', '']].concat(rows) };
      }
      return { kicker: sel.kind === 'data' ? 'Training point #' + sel.id : `The place ${vec(x, 2)}`, color: C.blue, title: `log p(x) = ${F(e.logDensity, 3)}`, body: '<p>The E step splits this point among the components in proportion to π<sub>k</sub> times each Gaussian\'s density here.</p>', tex: `p(x)=\\sum_k\\pi_k\\,\\mathcal N(x;\\mu_k,\\Sigma_k),\\quad \\log p(${T.n(x[0], 2)},${T.n(x[1], 2)})=${T.n(e.logDensity, 3)}`, rows };
    }
    function cardKDE(sel, C) {
      if (!X.length) return { title: 'No data', body: '<p>Add training points.</p>' };
      if (sel.kind === 'gen' && gen[sel.id]) {
        const g = gen[sel.id], b = bank[sel.id], s = X[g.src];
        return { kicker: 'Generated sample #' + sel.id, color: C.orange, title: `A copy of training point #${g.src}, blurred`, body: `<p>u = ${F(b.u, 3)} picked training point #${g.src} (u × n rounded down); the sample is that point plus h times standard normal noise. The dashed circle has radius h.</p>`, tex: `x=x_{${g.src}}+h\\,z=${tv(s)}+${T.n(st.h, 3)}${tv(b.z, 2)}=${tv(g.x)}`, rows: [['distance moved', F(Math.hypot(g.x[0] - s[0], g.x[1] - s[1]), 3)], ['bandwidth h', F(st.h, 3)]] };
      }
      const x = sel.kind === 'data' ? X[sel.id] : sel.x;
      if (!x) return null;
      const e = A.kdeExplain(X, st.h, x), top = e.share.map((s, i) => [s, i]).sort((a, b) => b[0] - a[0]).slice(0, 5);
      return { kicker: sel.kind === 'data' ? 'Training point #' + sel.id + ' (a kernel center)' : `The place ${vec(x, 2)}`, color: C.orange, title: `log p̂(x) = ${F(e.logDensity, 3)}`, body: `<p>The density here is the average of ${X.length} Gaussian bumps. The nearest kernels contribute almost all of it${sel.kind === 'data' ? '; the circles show this kernel\'s h and 2h' : ''}.</p>`, tex: `\\hat p(x)=\\frac1{${X.length}}\\sum_i\\frac{1}{2\\pi h^2}e^{-\\lVert x-x_i\\rVert^2/2h^2},\\ \\ h=${T.n(st.h, 3)}`, rows: [['kernel', 'share of p̂(x)']].concat(top.map(([s, i]) => [`#${i} at ${vec(X[i], 2)}`, bar(s, C.orange)])) };
    }
    function cardGAN(sel, C) {
      const ns = ganM.loss === 'ns';
      if (sel.kind === 'z') {
        const x = ganM.gen(sel.z), d = ganM.d(x);
        return { kicker: 'Latent point', color: zcolor(sel.z, C), title: `G(z) lands at ${vec(x, 2)}`, body: `<p>The generator maps this z to the marked point. The discriminator gives it D = ${F(d, 3)}. Nearby z map to nearby points: the generator is a smooth function, so covering separate modes forces it to stretch the latent plane.</p>`, tex: `G${tv(sel.z, 2)}=${tv(x)},\\quad D(G(z))=${T.n(d, 3)}` };
      }
      const x = sel.kind === 'gen' ? gen[sel.id] && gen[sel.id].x : sel.kind === 'data' ? X[sel.id] : sel.x;
      if (!x) return null;
      const e = ganM.genGrad(x), lr = A.softplus(-e.logit), lf = A.softplus(e.logit);
      const rows = [['discriminator logit a', F(e.logit, 3)], ['D(x) = σ(a)', F(e.D, 3)], ['−log D(x) (if real)', F(lr, 3)], ['−log(1 − D(x)) (if fake)', F(lf, 3)]];
      const gtex = `\\nabla_x L_G=\\frac{\\partial L_G}{\\partial a}\\nabla_x a=(${T.n(e.dLda, 3)})\\nabla_x a=${tv(e.grad)}`;
      if (sel.kind === 'gen') {
        const z = gen[sel.id].z;
        return { kicker: 'Fake point #' + sel.id, color: zcolor(z, C), title: e.D > 0.5 ? `D is fooled: ${F(e.D, 3)} "real"` : `D calls it fake: ${F(e.D, 3)} "real"`, body: `<p>This point is G(z) for z = ${vec(z, 2)}. Its generator loss is ${ns ? '−log D(x)' : 'log(1 − D(x))'} = ${F(e.lossG, 3)}. The bold arrow is −∇ₓL<sub>G</sub>: backpropagation through D tells G which way to move this point to look more real.${ns ? '' : ' With the minimax loss, ∂L/∂a = −D(x) is tiny when D is confident the point is fake, so the generator barely learns (saturation).'}</p>`, tex: [ns ? `L_G=-\\log D(x)=${T.n(e.lossG, 3)},\\quad \\frac{\\partial L_G}{\\partial a}=D(x)-1` : `L_G=\\log(1-D(x))=${T.n(e.lossG, 3)},\\quad \\frac{\\partial L_G}{\\partial a}=-D(x)`, gtex], rows };
      }
      return { kicker: sel.kind === 'data' ? 'Real training point #' + sel.id : `The place ${vec(x, 2)}`, color: e.D > 0.5 ? C.teal : C.rose, title: `D(x) = ${F(e.D, 3)}`, body: `<p>${sel.kind === 'data' ? `D should say "real" here. Its loss on this point is −log D(x) = ${F(lr, 3)}.` : 'The discriminator\'s belief that a point here is real. Teal regions attract fake points; rose regions repel them.'} A perfect generator would leave D = 0.5 everywhere (loss log 4 ≈ 1.386 per pair).</p>`, tex: [`D(x)=\\sigma(a)=\\frac{1}{1+e^{${T.n(-e.logit, 3)}}}=${T.n(e.D, 3)}`, gtex], rows };
    }
    function cardVAE(sel, C) {
      if (sel.kind === 'z' || sel.kind === 'gen') {
        const z = sel.kind === 'z' ? sel.z : gen[sel.id] && gen[sel.id].z;
        if (!z) return null;
        const mu = vaeM.decode(z), lp = -Math.log(2 * Math.PI) - 0.5 * (z[0] * z[0] + z[1] * z[1]);
        const g = sel.kind === 'gen' ? gen[sel.id] : null;
        return { kicker: sel.kind === 'z' ? 'Latent point' : 'Generated sample #' + sel.id, color: zcolor(z, C), title: `Decoder mean ${vec(mu, 2)}`, body: `<p>${sel.kind === 'gen' ? 'This sample started as z drawn from the prior N(0, I). ' : ''}The decoder maps z to the mean of p(x | z) = N(x̂, σₓ²I) with σₓ = ${vaeM.sx}.${g && st.dnoise ? ' The sample adds σₓ times its own noise.' : ''} Latent points far outside the dashed circles (1 and 2 standard deviations of the prior) are rarely drawn, so the decoder is untrained there.</p>`, tex: [`\\hat x=\\text{dec}${tv(z, 2)}=${tv(mu)}`].concat(g && st.dnoise ? [`x=\\hat x+\\sigma_x\\varepsilon=${tv(mu)}+${vaeM.sx}${tv(g.e, 2)}=${tv(g.x)}`] : []), rows: [['log prior density log N(z; 0, I)', F(lp, 3)]] };
      }
      const x = sel.kind === 'data' ? X[sel.id] : sel.x;
      if (!x) return null;
      const e = vaeExplain(x, sel.kind === 'data' ? sel.id : 0), s2 = vaeM.sx * vaeM.sx;
      return { kicker: sel.kind === 'data' ? 'Training point #' + sel.id : `The place ${vec(x, 2)} (encoded as if it were data)`, color: C.purple, title: `ELBO ≈ ${F(e.elbo, 2)}`, body: `<p>The encoder maps x to a Gaussian in latent space (the ellipse on the right), one sample z is drawn from it with fixed noise ε, and the decoder maps z back (purple point). The objective adds the reconstruction error and β times the KL term (β = ${F(vaeM.beta, 2)}).</p>`,
        tex: [`\\mu=${tv(e.mu)},\\ \\ \\sigma=${tv(e.sd)}`, `z=\\mu+\\sigma\\odot\\varepsilon=${tv(e.mu, 2)}+${tv(e.sd, 2)}\\odot${tv(e.eps, 2)}=${tv(e.z)}`, `\\hat x=\\text{dec}(z)=${tv(e.xh)},\\quad \\frac{\\lVert x-\\hat x\\rVert^2}{2\\sigma_x^2}=${T.n(e.rec, 3)}`, `\\mathrm{KL}=\\tfrac12\\sum_j(\\mu_j^2+\\sigma_j^2-1-\\log\\sigma_j^2)=${T.n(e.kl, 3)}`, `\\text{ELBO}=-${T.n(e.rec, 3)}-\\log(2\\pi\\sigma_x^2)-${T.n(e.kl, 3)}=${T.n(e.elbo, 3)}`],
        rows: [['training objective L', F(e.loss, 3)], ['σₓ² (decoder variance)', F(s2, 3)], ['reconstruction error ‖x − x̂‖', F(Math.hypot(x[0] - e.xh[0], x[1] - e.xh[1]), 3)]] };
    }
    function cardDiff(sel, C) {
      if (!X.length) return { title: 'No data', body: '<p>Add training points.</p>' };
      const t = curT(st.k), ab = sch.abar[t];
      if (sel.kind === 'part' && res) {
        const i = sel.id, last = res.path.length - 1, k = Math.min(st.k, last - 1);
        if (!res.path[0][i] || k < 0) return null;
        const c = res.coef[k], x = res.path[k][i], e = res.eps[k][i], z = res.zs[k][i], nx = res.path[k + 1][i], x0 = res.x0s[k][i];
        const sc = [-e[0] / Math.sqrt(1 - c.abT), -e[1] / Math.sqrt(1 - c.abT)];
        const skipped = c.t - c.s > 1, ddim = res.sampler === 'ddim';
        const tex = [`\\bar\\alpha_{${c.t}}=${T.n(c.abT, 4)},\\ \\ \\bar\\alpha_{${c.s}}=${T.n(c.abS, 4)},\\ \\ \\alpha${skipped ? "'" : ''}=\\frac{\\bar\\alpha_{${c.t}}}{\\bar\\alpha_{${c.s}}}=${T.n(c.alpha, 4)},\\ \\ \\beta${skipped ? "'" : ''}=${T.n(c.beta, 4)}`,
          `\\hat\\varepsilon=${tv(e)},\\quad \\nabla\\log p_t=-\\frac{\\hat\\varepsilon}{\\sqrt{1-\\bar\\alpha_t}}=${tv(sc, 2)}`];
        if (ddim) tex.push(`\\hat x_0=\\frac{x_t-\\sqrt{1-\\bar\\alpha_t}\\,\\hat\\varepsilon}{\\sqrt{\\bar\\alpha_t}}=${tv(x0)}`, `x_{${c.s}}=\\sqrt{\\bar\\alpha_{${c.s}}}\\,\\hat x_0+\\sqrt{1-\\bar\\alpha_{${c.s}}}\\,\\hat\\varepsilon=${T.n(Math.sqrt(c.abS), 3)}${tv(x0, 2)}+${T.n(Math.sqrt(1 - c.abS), 3)}${tv(e, 2)}=${tv(nx)}`);
        else tex.push(`x_{${c.s}}=\\tfrac{1}{\\sqrt{\\alpha}}\\Big(x_t-\\tfrac{\\beta}{\\sqrt{1-\\bar\\alpha_t}}\\hat\\varepsilon\\Big)+\\sigma z=${T.n(c.c1, 3)}\\Big(${tv(x, 2)}-${T.n(c.c2, 3)}${tv(e, 2)}\\Big)+${T.n(c.sigma, 3)}${tv(z, 2)}=${tv(nx)}`);
        let note = `<p>Particle #${i} at t = ${c.t}, position ${vec(x, 3)}. ${ddim ? 'DDIM (η = 0) moves deterministically: it predicts the clean point x̂₀ and re-noises it to the next noise level with the same ε̂. It is a step of the probability-flow ODE.' : `DDPM removes the predicted noise and adds fresh noise σz, with σ² the posterior variance β̃ = (1 − ᾱ_s)/(1 − ᾱ_t)·β${c.s === 0 ? ' (zero on the last step)' : ''}.`}${skipped ? ` The sampler skips from t = ${c.t} to ${c.s}, so α and β are the respaced values α′ = ᾱ_t/ᾱ_s, β′ = 1 − α′.` : ''}</p>`;
        const rows = [['next step', `t = ${c.t} → ${c.s}`], ['predicted clean point x̂₀', vec(x0)]];
        if (st.score !== 'net') { const m = A.mixScore(X, c.abT, st.score === 'smooth' ? st.bw : 0, x); rows.push(['strongest training point', `#${m.top}, weight ${F(m.maxW, 3)}`]); if (st.score === 'oracle' && m.maxW > 0.9) note += `<p class="gn-warn">One training point (#${m.top}) carries ${(100 * m.maxW).toFixed(0)}% of the weight: the oracle is pulling this particle onto a copy of it.</p>`; }
        if (resB && resB.path[0][i]) rows.push(['right panel, final position', vec(resB.final[i])]);
        rows.push(['final position (t = 0)', vec(res.final[i])]);
        return { kicker: `${ddim ? 'DDIM' : 'DDPM'} step · ${SCORE[st.score]}`, color: C.blue, title: `Particle #${i}: t = ${c.t} → ${c.s}`, body: note + (st.k >= last ? '<p>(At t = 0 the path is finished: this is its last step.)</p>' : ''), tex, rows };
      }
      if (sel.kind === 'data' && X[sel.id]) {
        const x0 = X[sel.id], ep = fwdEps[sel.id] || [0, 0], xt = A.noisy(x0, ep, ab), mdl = scoreModel(), eh = ab < 1 ? mdl.eps(xt, ab) : [0, 0];
        const xh = ab < 1 ? [(xt[0] - Math.sqrt(1 - ab) * eh[0]) / Math.sqrt(ab), (xt[1] - Math.sqrt(1 - ab) * eh[1]) / Math.sqrt(ab)] : x0;
        return { kicker: 'Training point #' + sel.id + ' · forward noising', color: C.slate, title: `t = ${t}: ${(100 * Math.sqrt(ab)).toFixed(0)}% signal`, body: '<p>The forward process jumps straight to any t: shrink the point by √ᾱ<sub>t</sub> and add √(1−ᾱ<sub>t</sub>) times its own fixed noise ε. The denoiser then tries to recover the noise from x<sub>t</sub> alone (green point on the right).</p>', tex: [`x_t=\\sqrt{\\bar\\alpha_t}\\,x_0+\\sqrt{1-\\bar\\alpha_t}\\,\\varepsilon=${T.n(Math.sqrt(ab), 3)}${tv(x0, 2)}+${T.n(Math.sqrt(1 - ab), 3)}${tv(ep, 2)}=${tv(xt)}`, `\\hat\\varepsilon=${tv(eh)}\\ \\ (\\text{true }\\varepsilon=${tv(ep, 3)}),\\quad \\hat x_0=${tv(xh)}`], rows: [['ᾱₜ', F(ab, 4)], ['noise error ‖ε̂ − ε‖²', F((eh[0] - ep[0]) ** 2 + (eh[1] - ep[1]) ** 2, 3)]] };
      }
      if (sel.kind === 'q') {
        const x = sel.x, mdl = scoreModel(); if (ab >= 1) return { title: 't = 0', body: '<p>At t = 0 there is no noise and the score of the empirical data is undefined. Move the step slider.</p>' };
        const s = mdl.score(x, ab), e = mdl.eps(x, ab), tw = [(x[0] + (1 - ab) * s[0]) / Math.sqrt(ab), (x[1] + (1 - ab) * s[1]) / Math.sqrt(ab)];
        const rows = [['ᾱₜ', F(ab, 4)], ['|score|', F(Math.hypot(s[0], s[1]), 3)]];
        if (st.score !== 'net') { const m = A.mixScore(X, ab, st.score === 'smooth' ? st.bw : 0, x); rows.push(['log pₜ(x)', F(m.logp, 3)], ['strongest training point', `#${m.top}, weight ${F(m.maxW, 3)}`]); }
        return { kicker: `The place ${vec(x, 2)} at t = ${t}`, color: C.teal, title: 'Score: the direction of higher density', body: `<p>The score points toward where noised data is denser. Tweedie\'s formula turns it into the best guess of the clean point (the teal dot${st.score === 'net' ? ', not drawn for the network' : ''}).</p>`, tex: [`\\nabla\\log p_t(x)=${tv(s)},\\quad \\hat\\varepsilon=-\\sqrt{1-\\bar\\alpha_t}\\,\\nabla\\log p_t=${tv(e)}`, `\\mathbb E[x_0\\mid x_t]=\\frac{x_t+(1-\\bar\\alpha_t)\\nabla\\log p_t}{\\sqrt{\\bar\\alpha_t}}=${tv(tw)}`], rows };
      }
      return null;
    }
    const insp = PG.inspector(L.insp, {
      same: (a, b) => a && b && a.kind === b.kind && a.id === b.id,
      idle: () => { const c = IDLE[st.method](); c.kicker = NAME[st.method]; c.title = 'How it generates'; c.foot = METRIC_FOOT; return c; },
      explain: sel => {
        const C = PG.col(), m = st.method;
        if (m === 'gmm') return cardGMM(sel, C);
        if (m === 'kde') return cardKDE(sel, C);
        if (m === 'gan') return ganM ? cardGAN(sel, C) : null;
        if (m === 'vae') return vaeM ? cardVAE(sel, C) : null;
        return cardDiff(sel, C);
      },
      onPin: () => draw()
    });

    /* ---------- start ---------- */
    syncRail();
    ensureNets();
    newData(true);
    buildOptions();
    update(true);
    if (st.method === 'gan' || st.method === 'vae') { if (X.length) runner.play(); }
    if (st.method === 'diff' && st.score === 'net') startNet();
    const offR = PG.onResize(L.stage, () => { for (const k in heatCache) delete heatCache[k]; draw(); }), offT = PG.onTheme(() => draw());
    api.about(`<h2>How to use this lab</h2>
<ul><li><b>Pick a target and a method:</b> a Gaussian mixture, a kernel density estimate (KDE), a generative adversarial network (GAN), a variational autoencoder (VAE) or a diffusion model. The faint dots are the training points; the colored dots are ${NG} generated samples. The same target works for all five methods, so you can compare them on equal terms. "Draw your own" lets you paint the training points (Paint, then drag; Erase removes them).</li>
<li><b>Inspect.</b> Hover anything to preview, click to pin: a generated sample, a training point, a mixture component (its center cross), a latent point (right panel, for the GAN and the VAE), a diffusion particle, or an empty place. The Inspector shows the formula with this point's numbers. Esc clears the pin.</li>
<li><b>Run.</b> The run controls step expectation-maximization (EM) for the mixture, train the GAN and the VAE live, and play the diffusion timeline. The GAN also has single discriminator and generator steps.</li>
<li><b>Diffusion.</b> Two samplers: DDPM (denoising diffusion probabilistic model, stochastic) and DDIM (denoising diffusion implicit model, deterministic: a step of the probability-flow ordinary differential equation, ODE). Drag the step slider (or use the arrow keys on the plane) to scrub time. Pin a particle to see its whole path with the score arrows along it. Compare two samplers or two step counts in the right panel, from the same starting noise.</li>
<li><b>Quality.</b> Energy distance compares the generated samples with a fresh sample of the target (lower is better; the note gives the score of a fresh sample for scale). On the ring, the lab also counts how many of the 8 modes are covered.</li></ul>
<h2>Things to try</h2>
<ul><li><b>Memorization.</b> Diffusion with the exact oracle (the defaults: T = 200, cosine schedule, 200 steps). Read the Copies tile and pin a particle near the end: why do so many samples land on training points? Then switch to Smoothed: what does the bandwidth trade?</li>
<li><b>Deterministic versus stochastic.</b> Diffusion with the smoothed score, Compare: other sampler. Both panels start from the same noise \\(x_T\\). Press "New z only" a few times: which panel changes, and why? Then set 5 sampling steps: which sampler degrades less?</li>
<li><b>Mode collapse.</b> GAN on the ring with the generator learning rate near 0.003 and the discriminator near 0.0003, then Reset and Train. Watch the generator chase one or two modes at a time. Then set both to 0.001 and Reset. How many modes does each run cover after about 1500 iterations?</li>
<li><b>Saturation.</b> GAN with the Minimax generator loss: pin a fake point where D is near 0 and compare \\(\\partial L_G/\\partial a\\) with the non-saturating loss.</li>
<li><b>The KL trade-off.</b> VAE on two moons with β = 0.02, then β = 5. Watch the latent view and the samples: when does the encoder ignore the prior, and when does it ignore the data?</li>
<li><b>Choosing h.</b> KDE on the Swiss roll: find the bandwidth with the lowest energy distance on the chart, then compare h = 0.01 (copies) and h = 0.5 (blur).</li>
<li><b>EM step by step.</b> Mixture with K = 8 on the ring: press Reset, then EM step a few times and watch the soft assignments sharpen. Try K = 3: which modes get merged?</li></ul>
<p>Everything here is computed in your browser and checked against closed forms, NumPy, SciPy and scikit-learn (EM against GaussianMixture, kernel density against KernelDensity, the oracle score against finite differences, the samplers against their update formulas).</p>`);
    return {
      destroy() { dead = true; runner.destroy(); stopNet(); offs.forEach(f => f()); offR(); offT(); insp.destroy(); cancelAnimationFrame(dsoon); }
    };
  });
})();
