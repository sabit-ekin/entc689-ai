/* Playgrounds · Physics-informed networks (#play-pinn).
   A damped spring u'' + c u' + k u = 0, u(0) = 1, u'(0) = 0 (c = 3, k = 225), learned by small tanh networks from a few
   measurements. The math is section 9.4's (window.C9P, through PGA.pinn in pinn-algo.js): the same network, loss,
   hand-written gradients and Adam with 30,000 steps.
     Forward problem: A (orange) fits the measurements only; B (blue) also pays for breaking the equation at the
       collocation points and for missing the start conditions, weighted by λ.
     Inverse problem: one network learns the motion and the damping c together, from noisy measurements.
   Modes (link param mx): Classic; Inside the loss (a block diagram of the loss with Replay); Guess first.
   Your data (catalog uses 'data'): a table of time and displacement; the lab rescales it and learns the damping. */
(function () {
  'use strict';
  const A = window.PGA.pinn, P = A.P, esc = PG.esc, F = PG.fmt, T = PG.tex.n;
  const MIXES = [
    ['classic', 'Classic', ''],
    ['loss', 'Inside the loss', 'A block diagram of what the network pays for. Press Replay to build the loss one box at a time; click any box for its math with the current numbers.'],
    ['guess', 'Guess first', 'Make a guess about the result, then the lab trains and shows whether you were right.']
  ];
  const LOWER = { loss: 'Loss', res: 'Residual', c: 'Damping c' };
  const CHUNK = 100;               // Adam steps per runner step
  const HIST = 100;                // record the loss every HIST steps
  const SPEEDS = [['Slow', 1], ['Normal', 2], ['Fast', 5]];

  if (!document.getElementById('pn-style')) {
    const s = document.createElement('style'); s.id = 'pn-style';
    s.textContent = '.pg-stage.pn-stage{grid-template-rows:minmax(0,1.6fr) minmax(0,1fr)}'
      + '.pg-stage.pn-mix{grid-template-rows:22em 12em auto;align-content:start}'
      + '.pn-bar{display:flex;gap:.4em;align-items:center;flex-wrap:wrap;margin:.1em 0 .5em;font-size:.92em;color:var(--ink-2)}'
      + '.pn-src{font-size:.86em;line-height:1.4;padding:.5em .6em;border:1px solid var(--line);border-radius:8px;background:var(--sunk);display:flex;flex-direction:column;gap:.3em;margin:.3em 0}.pn-src[hidden]{display:none}'
      + '.pn-cite{font-size:.9em;color:var(--ink-2)}.pn-msg{color:var(--warn)}'
      + '.pn-guess{min-height:15em}.pn-guess .pg-guess{padding:.6em .4em}.pn-verdict{text-align:center;margin:.4em 0 0;min-height:3em}'
      + '.pn-guess .btn:disabled{opacity:.5;cursor:default}.pn-guess .btn[aria-pressed=true]{opacity:1;background:color-mix(in srgb,var(--c) 18%,var(--surface));font-weight:700}'
      + '.pn-verdict b.ok{color:var(--good)}.pn-verdict b.no{color:var(--warn)}'
      + '@media (max-width:760px){.pg-stage.pn-stage,.pg-stage.pn-mix{grid-template-rows:auto}.pg-stage>.pg-cv.pn-u{min-height:0;height:74vw}.pg-stage>.pg-cv.pn-l{min-height:0;height:54vw}}';
    document.head.appendChild(s);
  }

  PG.register('pinn', function (body, api) {
    const Q = api.params, HAS_DATA = !!(PG.data && window.PGA.data);
    const num = (v, lo, hi, d) => { const x = +v; return v != null && v !== '' && isFinite(x) ? Math.max(lo, Math.min(hi, x)) : d; };
    const st = {
      pr: Q.pr === 'inv' ? 'inv' : 'fwd',
      mx: MIXES.some(m => m[0] === Q.mx) ? Q.mx : 'classic',
      d: HAS_DATA && (Q.d === 'own' || Q.d === 'spring') ? Q.d : 'sim',
      lamI: Math.round(num(Q.lam, 0, 5, 4)), nc: Math.round(num(Q.nc, 2, 80, 60)),
      nd: Math.round(num(Q.nd, 2, 30, Q.pr === 'inv' ? 15 : 10)), reach: num(Q.reach, 0.1, 1, Q.pr === 'inv' ? 1 : 0.36),
      noise: num(Q.noise, 0, 0.3, Q.pr === 'inv' ? 0.05 : 0),
      lo: LOWER[Q.lo] ? Q.lo : null,
      show: { exact: Q.ex !== '0', colloc: true },
      rev: -1, guess: null, score: [0, 0]
    };
    if (!st.lo) st.lo = st.pr === 'inv' ? 'c' : 'res';
    let R = null, hist = [], EXT = null, extMsg = '', dead = false, finishT = 0, playT = 0, tSel = 0.5;

    /* ---------- layout ---------- */
    const L = PG.layout(body);
    const grow = PG.grow(body, { stick: st.mx === 'classic' });
    const modeBar = PG.modes(body, MIXES, st.mx, v => setMix(v));

    const gProb = PG.ui.group(L.rail, 'Problem', { lead: true });
    const segProb = PG.ui.seg(gProb, { label: '', value: st.pr, options: [['fwd', 'Forward', 'The damping c = 3 is known; find the motion'], ['inv', 'Inverse', 'The damping is unknown; learn it from the measurements']], onChange: v => setProblem(v) });
    const probNote = PG.ui.note(gProb, '');

    const gRun = PG.ui.group(L.rail, 'Run · train', { run: true });
    const run = PG.runner(gRun, {
      playLabel: 'Train', stepLabel: 'Step', speeds: SPEEDS, speed: 1,
      step: () => {
        if (st.mx === 'guess' && st.guess == null && !A.finished(R)) { guessNudge(); return false; }
        if (A.finished(R)) return false;
        advance(CHUNK);
        return !A.finished(R);
      },
      reset: () => newRun(),
      toEnd: () => finishAsync(),
      draw: () => { drawAll(); paintRun(); insp.refresh(); if (A.finished(R)) reveal(); },   // Step never calls done
      done: () => { paintRun(); reveal(); },
      visible: () => !!L.stage.offsetParent
    });
    const met = PG.ui.metrics(gRun, ['Steps', 'A', 'B']);
    const runNote = PG.ui.note(gRun, '');

    const gA = PG.ui.group(L.rail, 'Data only', { ab: 'A', color: 'orange' });
    PG.ui.note(gA, 'Learns from the measurements alone: it pays only for missing them.');
    const gB = PG.ui.group(L.rail, 'With physics', { ab: 'B', color: 'blue' });
    const sLam = PG.ui.slider(gB, { label: 'Physics weight λ', min: 0, max: 5, value: st.lamI, fmt: i => (A.LAMS[i] === 0 ? '0 (off)' : String(A.LAMS[i])), onChange: v => { st.lamI = v; newRun(); } });
    const sNc = PG.ui.slider(gB, { label: 'Collocation points', min: 2, max: 80, value: st.nc, onChange: v => { st.nc = v; newRun(); } });
    const bNote = PG.ui.note(gB, '');

    const gData = PG.ui.group(L.rail, 'Measurements');
    let selData = null;
    const SAMPLES = [{ id: 'spring', name: 'A different spring (made up)', file: 'data:text/csv;charset=utf-8,' + encodeURIComponent(A.springCSV()), about: '40 noisy readings over 0.8 s, centimeters; damping and stiffness unknown to the lab',
      cite: 'Simulated for this lab: c = 5 per second, k = 400 per second squared, released from 2.5 cm at rest, with noise. Learn c and compare.', spec: { label: 1, x: 0 } }];
    if (HAS_DATA) selData = PG.ui.select(gData, { label: 'Source', value: st.d, options: [['sim', 'The spring of section 9.4'], ['spring', 'A different spring (made up)'], ['own', 'Your data (paste or upload)…']], onChange: v => pickData(v) });
    const srcCard = PG.el(gData, 'div', 'pn-src'); srcCard.hidden = true;
    const sNd = PG.ui.slider(gData, { label: 'Measurements', min: 2, max: 30, value: st.nd, onChange: v => { st.nd = v; newRun(); } });
    const sReach = PG.ui.slider(gData, { label: 'Measured up to t', min: 0.1, max: 1, step: 0.02, value: st.reach, fmt: v => v.toFixed(2) + ' s', onChange: v => { st.reach = v; newRun(); } });
    const sNoise = PG.ui.slider(gData, { label: 'Noise σ', min: 0, max: 0.3, step: 0.01, value: st.noise, fmt: v => v.toFixed(2), onChange: v => { st.noise = v; newRun(); } });
    if (HAS_DATA) PG.ui.buttons(gData, [{ label: 'Your data…', primary: true, title: 'Paste or upload a table with a time column and a displacement column', onClick: () => openData() }, { label: 'Download CSV', title: 'Save the measurements as a table', onClick: () => exportCSV() }]);

    const gShow = PG.ui.group(L.rail, 'Show');
    const segLo = PG.ui.seg(gShow, { label: 'Lower panel', value: st.lo, options: [['res', 'Residual'], ['loss', 'Loss'], ['c', 'Damping c']], onChange: v => { st.lo = v; save(); drawAll(); } });
    const chkEx = PG.ui.check(gShow, { label: 'Exact motion (dashed)', value: st.show.exact, onChange: v => { st.show.exact = v; save(); drawAll(); } });
    PG.ui.check(gShow, { label: 'Collocation points ▲', value: st.show.colloc, onChange: v => { st.show.colloc = v; drawAll(); } });

    /* ---------- stage ---------- */
    let cvU = null, cvL = null, diag = null, offU = () => {}, offL = () => {};
    function buildStage() {
      offU(); offL();
      [...L.stage.children].forEach(c => { if (!c.classList.contains('pgd-ov')) c.remove(); });
      L.stage.className = 'pg-stage ' + (st.mx === 'classic' ? 'pn-stage' : 'pn-mix');
      cvU = PG.canvas(L.stage, { label: 'Displacement against time', cls: 'pn-u' });
      cvL = PG.canvas(L.stage, { label: 'Lower panel', cls: 'pn-l' });
      diag = null;
      if (st.mx !== 'classic') {
        diag = PG.dpanel(L.stage, { onBox: id => onBox(id), onHover: id => { if (st.mx === 'loss') insp.hover(id && id.startsWith('pn') ? { kind: 'box', id: id.slice(2) } : null); } });
        diag.addEventListener('click', onPanelBtn);
      }
      offU = PG.pointer(cvU.el, { hover: p => insp.hover(pickU(p)), leave: () => insp.hover(null), click: p => { const s = pickU(p); if (s && s.kind === 't') tSel = s.t; insp.toggle(s); drawAll(); } });
      offL = PG.pointer(cvL.el, { hover: p => insp.hover(pickL(p)), leave: () => insp.hover(null), click: p => { const s = pickL(p); if (s && s.kind === 't') tSel = s.t; insp.toggle(s); drawAll(); } });
      cvU.el.addEventListener('keydown', onKey);
    }
    function onKey(e) {
      const d = { ArrowRight: 0.01, ArrowLeft: -0.01, ArrowUp: 0.05, ArrowDown: -0.05 }[e.key];
      if (d == null && e.key !== 'Enter') return;
      e.preventDefault();
      if (d != null) tSel = Math.max(0, Math.min(1, Math.round((tSel + d) * 100) / 100));
      insp.pin({ kind: 't', id: 't', t: tSel }); drawAll();
    }

    /* ---------- runs ---------- */
    const inv = () => st.pr === 'inv';
    const ext = () => st.d !== 'sim' && EXT;
    const lam = () => (inv() ? Math.max(A.LAMS[st.lamI], A.LAMS[1]) : A.LAMS[st.lamI]);
    function newRun() {
      stopAll();
      R = A.setup({ problem: st.pr, lam: lam(), nd: st.nd, reach: st.reach, nc: st.nc, noise: st.noise, seed: 7, ext: ext() ? EXT.prep : null });
      hist = []; record();
      if (st.mx === 'guess') { st.guess = null; }
      syncRail(); save(); paintGuess(); drawAll(); paintRun(); insp.refresh();
    }
    function record() {
      const h = { it: R.nets[0].it, n: R.nets.map((net, i) => A.terms(net, R, i)) };
      if (inv()) h.c = R.nets[0].cc;
      hist.push(h);
    }
    function advance(n) {
      let left = n;
      while (left > 0 && !A.finished(R)) {
        const to = Math.min(left, HIST - (R.nets[0].it % HIST));
        left -= A.train(R, to);
        if (R.nets[0].it % HIST === 0) record();
      }
    }
    // reduced motion: train to the end in slices, without drawing each one
    function finishAsync() {
      clearTimeout(finishT);
      if (st.mx === 'guess' && st.guess == null) { guessNudge(); return; }
      const slice = () => {
        if (dead) return;
        const t0 = performance.now();
        do advance(CHUNK); while (!A.finished(R) && performance.now() - t0 < 14);
        run.info(`Training… ${Math.round(100 * R.nets[0].it / A.STEPS)} %`);
        if (A.finished(R)) { drawAll(); paintRun(); insp.refresh(); reveal(); return; }
        finishT = setTimeout(slice, 0);
      };
      finishT = setTimeout(slice, 0);
    }
    function stopAll() { run.stop(); clearTimeout(finishT); clearTimeout(playT); stopReplay(); }

    function setProblem(v) {
      if (v === st.pr) return;
      if (v === 'fwd' && st.d !== 'sim') { st.d = 'sim'; EXT = null; if (selData) selData.set('sim', true); extMsg = 'The forward problem needs the damping to be known, so the lab went back to the spring of section 9.4.'; }
      st.pr = v;
      // each problem opens on the settings of its 9.4 playground
      if (v === 'inv') { st.nd = 15; st.reach = 1; st.noise = 0.05; st.lo = 'c'; if (st.lamI === 0) st.lamI = 4; }
      else { st.nd = 10; st.reach = 0.36; st.noise = 0; st.lo = 'res'; }
      sNd.set(st.nd, true); sReach.set(st.reach, true); sNoise.set(st.noise, true); sLam.set(st.lamI, true); segLo.set(st.lo, true);
      insp.pin(null); newRun(); if (diag) paintDiag();
    }
    function setMix(v) {
      stopAll(); st.mx = v; st.rev = -1; st.guess = null; modeBar.set(v); grow.stick(v === 'classic');
      insp.pin(null); buildStage(); newRun(); if (diag) paintDiag();
    }

    /* ---------- rail ---------- */
    function syncRail() {
      segProb.set(st.pr, true);
      probNote.innerHTML = inv()
        ? (ext() ? `Your measurements; the damping is learned, the stiffness read from the zero crossings.` : 'The damping c is unknown (the lab starts it at 0). The network learns it together with the motion.')
        : 'The damping c = 3 is known. Find the motion from a few measurements.';
      gA.hidden = inv();
      PG.ui.abHead(gB, inv() ? null : 'B', inv() ? 'Physics-informed network' : 'With physics', 'blue');
      sLam.el.querySelector('label').textContent = 'Physics weight λ';
      sNc.el.hidden = false;
      bNote.innerHTML = inv()
        ? (st.lamI === 0 ? 'λ = 0 would leave c without any gradient (only the equation mentions it), so the inverse problem uses λ = 0.001 instead.' : 'Pays for the measurements, plus λ times the equation residual at the collocation points' + (R && R.ic ? ' and the start conditions.' : '.'))
        : (st.lamI === 0 ? 'λ = 0: the physics is off, so B is the same network as A and they draw on top of each other.' : 'Pays for the measurements, plus λ times the equation residual at the collocation points and the start conditions u(0) = 1, u′(0) = 0.');
      const own = !!ext();
      sNd.el.hidden = sReach.el.hidden = sNoise.el.hidden = own;
      chkEx.el.hidden = own;
      segLo.el.querySelector('[data-v="c"]').hidden = !inv();
      if (!inv() && st.lo === 'c') { st.lo = 'res'; segLo.set('res', true); }
      paintSrc();
    }
    function paintSrc() {
      const own = ext();
      srcCard.hidden = !own && !extMsg;
      if (!own) { srcCard.innerHTML = extMsg ? `<span class="pn-msg">${esc(extMsg)}</span>` : ''; extMsg = ''; return; }
      const p = EXT.prep, m = EXT.meta;
      srcCard.innerHTML = `<span><b>${esc(m.name)}</b>: ${p.t.length} rows, time ${esc(EXT.names[0])} from ${F(p.t0, 3)} to ${F(p.t0 + p.S, 3)}, displacement ${esc(EXT.names[1])} up to ${F(p.M, 3)} in size.</span>`
        + `<span>${p.crossings} zero crossings → stiffness k ≈ ${F(A.unscaleK(p.k, p.S), 3)} (per time unit squared). The damping is learned.</span>`
        + p.notes.map(n => `<span class="pn-msg">${esc(n)}</span>`).join('')
        + (m.cite ? `<span class="pn-cite">${m.cite}</span>` : '')
        + (extMsg ? `<span class="pn-msg">${esc(extMsg)}</span>` : '');
      extMsg = '';
    }
    function paintRun() {
      if (!R) return;
      const it = R.nets[0].it, a = R.nets[0];
      const lab = gRun.querySelectorAll('.pg-mt span');
      if (inv()) {
        lab[1].textContent = ext() ? 'Damping c (yours)' : 'Damping c (true 3)'; lab[2].textContent = ext() ? 'Fit error (RMS)' : 'Error (RMS)';
        met.set(it.toLocaleString('en-US'), it ? F(ext() ? A.unscaleC(a.cc, EXT.prep.S) : a.cc, ext() ? 3 : 2) : '0', it ? F(ext() ? A.dataRMSE(a, R.data) * EXT.prep.M : A.exactRMSE(a), 3) : '–');
      } else {
        lab[1].textContent = 'Error A'; lab[2].textContent = 'Error B';
        met.set(it.toLocaleString('en-US'), it ? F(A.exactRMSE(R.nets[0]), 3) : '–', it ? F(A.exactRMSE(R.nets[1]), 3) : '–');
      }
      const done = A.finished(R);
      run.info(done ? `Done: ${A.STEPS.toLocaleString('en-US')} steps.` : it ? `${it.toLocaleString('en-US')} of ${A.STEPS.toLocaleString('en-US')} steps` : 'Untrained. Each Step is 100 Adam steps.');
      runNote.innerHTML = inv()
        ? (ext() ? 'Error is the root-mean-square (RMS) distance from your measurements, in your units.' : 'Error is the root-mean-square (RMS) distance from the exact motion over the whole second.')
        : 'Errors are the root-mean-square (RMS) distance of A and B from the exact motion over the whole second, not just where you measured.';
    }

    /* ---------- drawing ---------- */
    const box = (w, h, small) => ({ l: small ? 46 : 44, r: w - 14, t: small ? 14 : 34, b: h - (small ? 24 : 26) });
    const YM = 1.6;
    const tLab = (t, d) => (ext() ? F(EXT.prep.t0 + t * EXT.prep.S, 3) : t.toFixed(d || 1) + (t === 1 || d ? ' s' : ''));
    function drawAll() { if (!cvU) return; drawU(); drawL(); if (diag && st.mx === 'loss') paintDiag(); }
    function drawU() {
      if (!cvU.visible() || !R) return;
      const { ctx, w, h } = cvU.fit(), C = PG.col(), b = box(w, h);
      const X = t => b.l + (b.r - b.l) * t, Y = u => b.t + (b.b - b.t) * (YM - Math.max(-YM, Math.min(YM, u))) / (2 * YM);
      ctx.clearRect(0, 0, w, h);
      // measured stretch
      if (!ext()) { ctx.fillStyle = PG.rgba(C.gold, C.dark ? 0.16 : 0.13); ctx.fillRect(X(0), b.t, X(st.reach) - X(0), b.b - b.t); PG.text(ctx, 'measured', X(st.reach) - 4, b.t + 10, { C, size: 11, align: 'right', color: C.ink2 }); }
      ctx.strokeStyle = C.line; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(b.l, Y(0)); ctx.lineTo(b.r, Y(0)); ctx.moveTo(b.l, b.t); ctx.lineTo(b.l, b.b); ctx.stroke();
      for (let k = 0; k <= 5; k++) PG.text(ctx, tLab(k / 5), X(k / 5), b.b + 13, { C, size: 11, align: k === 5 ? 'right' : 'center', color: C.ink2 });
      [-1, 0, 1].forEach(u => PG.text(ctx, (ext() ? F(u * EXT.prep.M, 2) : String(u)).replace('-', '−'), b.l - 6, Y(u), { C, size: 11, align: 'right', color: C.ink2 }));
      // selected time
      const a = insp.active();
      if (a && a.kind === 't') { ctx.save(); ctx.strokeStyle = C.purple; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(X(a.t), b.t); ctx.lineTo(X(a.t), b.b); ctx.stroke(); ctx.restore(); }
      const M = 240;
      const line = (f, color, wd, dash) => {
        ctx.save(); ctx.beginPath(); ctx.rect(b.l, b.t - 2, b.r - b.l, b.b - b.t + 4); ctx.clip();
        ctx.strokeStyle = color; ctx.lineWidth = wd; ctx.setLineDash(dash || []); ctx.beginPath();
        for (let i = 0; i <= M; i++) { const t = i / M, y = Y(f(t)); i ? ctx.lineTo(X(t), y) : ctx.moveTo(X(t), y); }
        ctx.stroke(); ctx.restore();
      };
      if (st.show.exact && !ext()) line(A.truth, C.ink2, 1.6, [6, 4]);
      if (st.show.colloc && R.lam > 0) { ctx.fillStyle = C.blue; R.colloc.forEach(t => { const x = X(t); ctx.beginPath(); ctx.moveTo(x, b.b - 7); ctx.lineTo(x - 4, b.b); ctx.lineTo(x + 4, b.b); ctx.closePath(); ctx.fill(); }); }
      const netU = net => t => P.evalNet(net, t)[0];
      if (inv()) line(netU(R.nets[0]), C.blue, 2.6);
      else { line(netU(R.nets[0]), C.orange, 2.4); if (R.lam > 0) line(netU(R.nets[1]), C.blue, 2.6, [9, 3]); }
      // measurements
      for (let i = 0; i < R.data.t.length; i++) {
        const on = a && a.kind === 'm' && a.i === i;
        ctx.beginPath(); ctx.arc(X(R.data.t[i]), Y(R.data.u[i]), on ? 6 : 4.2, 0, 7); ctx.fillStyle = C.ink; ctx.fill(); ctx.lineWidth = on ? 3 : 1.6; ctx.strokeStyle = on ? C.purple : C.surface; ctx.stroke();
      }
      if (a && a.kind === 'col') { const x = X(R.colloc[a.i]); ctx.strokeStyle = C.purple; ctx.lineWidth = 2.5; ctx.beginPath(); ctx.arc(x, b.b - 3, 7, 0, 7); ctx.stroke(); }
      // axis name, then the legend on the same row
      const uName = ext() ? `u (${EXT.names[1]})` : 'u';
      PG.text(ctx, uName, 6, 16, { C, size: 11, bold: true, color: C.ink2 });
      ctx.font = `700 11px ${C.font}`;
      let lx = Math.max(b.l + 4, 6 + ctx.measureText(uName).width + 14);
      if (!inv()) { PG.abBadge(ctx, 'A', lx, 16, C.orange, 'data only', { C }); lx += 112; if (R.lam > 0) { PG.abBadge(ctx, 'B', lx, 16, C.blue, 'with physics', { C }); lx += 128; } }
      else { ctx.strokeStyle = C.blue; ctx.lineWidth = 2.6; ctx.beginPath(); ctx.moveTo(lx, 16); ctx.lineTo(lx + 20, 16); ctx.stroke(); PG.text(ctx, 'network', lx + 26, 16, { C, size: 12, bold: true }); lx += 96; }
      if (st.show.exact && !ext() && w > 420) { ctx.save(); ctx.strokeStyle = C.ink2; ctx.setLineDash([6, 4]); ctx.lineWidth = 1.6; ctx.beginPath(); ctx.moveTo(lx, 16); ctx.lineTo(lx + 22, 16); ctx.stroke(); ctx.restore(); PG.text(ctx, 'exact', lx + 28, 16, { C, size: 12, color: C.ink2 }); }
      cvU.el.setAttribute('aria-label', `Displacement against time: ${R.data.t.length} measurements${ext() ? '' : ', the exact motion dashed'}, ${inv() ? 'the network in blue' : 'network A (data only) in orange' + (R.lam > 0 ? ' and network B (with physics) in blue, dashed' : '')}, after ${R.nets[0].it} training steps. Arrow keys move a time marker; Enter explains it.`);
      cvU.map = { X, Y, b, ix: px => (px - b.l) / (b.r - b.l) };
    }
    function drawL() {
      if (!cvL.visible() || !R) return;
      const { ctx, w, h } = cvL.fit(), C = PG.col(), b = box(w, h, true);
      ctx.clearRect(0, 0, w, h);
      ctx.strokeStyle = C.line; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(b.l, b.b); ctx.lineTo(b.r, b.b); ctx.moveTo(b.l, b.t); ctx.lineTo(b.l, b.b); ctx.stroke();
      const lo = st.lo;
      cvL.map = { b, kind: lo };
      if (lo === 'res') {
        // the equation residual r(t) = (u'' + c u' + k u) / k of each network over the whole second
        const nets = inv() ? [[R.nets[0], C.blue, []]] : [[R.nets[0], C.orange, []]].concat(R.lam > 0 ? [[R.nets[1], C.blue, [9, 3]]] : []);
        const M = 200, rs = nets.map(([n]) => { const a = []; for (let i = 0; i <= M; i++) a.push(A.at(n, i / M, R).r); return a; });
        let top = 0.05; rs.forEach(a => a.forEach(v => { if (isFinite(v)) top = Math.max(top, Math.abs(v)); }));
        top = Math.min(top, 50);
        const X = t => b.l + (b.r - b.l) * t, Y = v => (b.t + b.b) / 2 - (b.b - b.t) / 2 * Math.max(-1, Math.min(1, v / top));
        ctx.strokeStyle = C.line; ctx.beginPath(); ctx.moveTo(b.l, Y(0)); ctx.lineTo(b.r, Y(0)); ctx.stroke();
        nets.forEach(([, col, dash], j) => { ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.setLineDash(dash); ctx.beginPath(); rs[j].forEach((v, i) => { const x = X(i / M), y = Y(v); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }); ctx.stroke(); ctx.restore(); });
        if (R.lam > 0) { ctx.fillStyle = C.blue; R.colloc.forEach(t => { const x = X(t); ctx.beginPath(); ctx.moveTo(x, b.b - 5); ctx.lineTo(x - 3, b.b); ctx.lineTo(x + 3, b.b); ctx.closePath(); ctx.fill(); }); }
        const a = insp.active(); if (a && a.kind === 't') { ctx.save(); ctx.strokeStyle = C.purple; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(X(a.t), b.t); ctx.lineTo(X(a.t), b.b); ctx.stroke(); ctx.restore(); }
        PG.text(ctx, '+' + F(top, 2), b.l - 5, b.t + 4, { C, size: 10, align: 'right', color: C.ink2 }); PG.text(ctx, '0', b.l - 5, Y(0), { C, size: 10, align: 'right', color: C.ink2 }); PG.text(ctx, '−' + F(top, 2), b.l - 5, b.b - 4, { C, size: 10, align: 'right', color: C.ink2 });
        PG.text(ctx, w < 560 ? 'residual r(t): 0 where it obeys the equation' : 'equation residual r(t) = (u″ + c u′ + k u) / k: zero where the network obeys the physics', b.l + 6, b.t + 4, { C, size: 11, color: C.ink2, halo: true });
        PG.text(ctx, 'time →', b.r, b.b + 12, { C, size: 10, align: 'right', color: C.ink2 });
        cvL.map.X = X; cvL.el.setAttribute('aria-label', 'Lower panel: the equation residual of each network across time; zero means the network obeys the equation there.');
      } else if (lo === 'loss') {
        // the loss of each network every 100 steps, on a log scale
        const ser = inv() ? [['L', 0, C.blue, [], 'total'], ['Ld', 0, C.gold, [], 'data'], ['Lr', 0, C.teal, [5, 3], 'equation']]
          : [['L', 0, C.orange, [], 'A total'], ['L', 1, C.blue, [], 'B total'], ['Lr', 1, C.teal, [5, 3], 'B equation'], ['Lr', 0, C.rose, [2, 3], 'A equation']];
        const val = (hh, s) => Math.max(1e-8, hh.n[s[1]][s[0]]);
        let lo10 = 0, hi10 = -8; hist.forEach(hh => ser.forEach(s => { const v = Math.log10(val(hh, s)); lo10 = Math.min(lo10, v); hi10 = Math.max(hi10, v); }));
        lo10 = Math.max(-8, Math.floor(lo10)); hi10 = Math.ceil(Math.max(hi10, lo10 + 1));
        const X = it => b.l + (b.r - b.l) * it / A.STEPS, Y = v => b.t + (b.b - b.t) * (hi10 - Math.log10(v)) / (hi10 - lo10);
        for (let e = lo10; e <= hi10; e++) { ctx.strokeStyle = PG.rgba(C.line, 0.6); ctx.beginPath(); ctx.moveTo(b.l, Y(10 ** e)); ctx.lineTo(b.r, Y(10 ** e)); ctx.stroke(); if ((hi10 - lo10) < 7 || e % 2 === 0) PG.text(ctx, '10' + String(e).replace('-', '⁻').replace(/\d/g, d => '⁰¹²³⁴⁵⁶⁷⁸⁹'[d]), b.l - 5, Y(10 ** e), { C, size: 10, align: 'right', color: C.ink2 }); }
        ser.forEach(s => { if (!inv() && s[1] === 1 && R.lam === 0) return; ctx.save(); ctx.strokeStyle = s[2]; ctx.lineWidth = 2; ctx.setLineDash(s[3]); ctx.beginPath(); hist.forEach((hh, i) => { const x = X(hh.it), y = Y(val(hh, s)); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }); ctx.stroke(); ctx.restore(); });
        let lx = b.l + 6;
        ser.forEach(s => { if (!inv() && s[1] === 1 && R.lam === 0) return; ctx.save(); ctx.strokeStyle = s[2]; ctx.lineWidth = 2; ctx.setLineDash(s[3]); ctx.beginPath(); ctx.moveTo(lx, b.t + 4); ctx.lineTo(lx + 16, b.t + 4); ctx.stroke(); ctx.restore(); PG.text(ctx, s[4], lx + 20, b.t + 4, { C, size: 10.5, halo: true }); ctx.font = `600 10.5px ${C.font}`; lx += 30 + ctx.measureText(s[4]).width; });
        PG.text(ctx, 'training steps →', b.r, b.b + 12, { C, size: 10, align: 'right', color: C.ink2 });
        cvL.el.setAttribute('aria-label', 'Lower panel: the loss of each network against training steps, on a log scale.');
      } else {
        // the damping estimate every 100 steps
        const cs = hist.map(hh => (ext() ? A.unscaleC(hh.c, EXT.prep.S) : hh.c)), ct = ext() ? null : P.C;
        let lo = Math.min(0, ...cs), hi = Math.max(ct ? 2 * ct : 1, ...cs); if (hi - lo < 1e-9) hi = lo + 1;
        const X = it => b.l + (b.r - b.l) * it / A.STEPS, Y = v => b.t + (b.b - b.t) * (hi - v) / (hi - lo);
        if (ct) { ctx.save(); ctx.setLineDash([6, 4]); ctx.strokeStyle = C.ink2; ctx.lineWidth = 1.4; ctx.beginPath(); ctx.moveTo(b.l, Y(ct)); ctx.lineTo(b.r, Y(ct)); ctx.stroke(); ctx.restore(); PG.text(ctx, 'true c = 3', b.r - 4, Y(ct) - 9, { C, size: 11, align: 'right', color: C.ink2, halo: true }); }
        ctx.strokeStyle = C.blue; ctx.lineWidth = 2.4; ctx.beginPath(); hist.forEach((hh, i) => { const x = X(hh.it), y = Y(cs[i]); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }); ctx.stroke();
        [lo, hi].concat(ct ? [ct] : []).forEach(v => PG.text(ctx, F(v, 2), b.l - 5, Y(v), { C, size: 10, align: 'right', color: C.ink2 }));
        PG.text(ctx, 'damping estimate c' + (ext() ? ' (per time unit)' : ''), b.l + 6, b.t + 4, { C, size: 11, color: C.ink2, halo: true });
        PG.text(ctx, 'training steps →', b.r, b.b + 12, { C, size: 10, align: 'right', color: C.ink2 });
        cvL.el.setAttribute('aria-label', 'Lower panel: the damping estimate against training steps' + (ct ? ', with the true value 3 dashed.' : '.'));
      }
    }
    function pickU(p) {
      const m = cvU && cvU.map; if (!m || !R) return null;
      for (let i = 0; i < R.data.t.length; i++) if (Math.hypot(m.X(R.data.t[i]) - p.x, m.Y(R.data.u[i]) - p.y) < 9) return { kind: 'm', id: 'm' + i, i };
      if (R.lam > 0 && st.show.colloc && p.y > m.b.b - 12 && p.y < m.b.b + 6) { let bi = -1, bd = 7; R.colloc.forEach((t, i) => { const d = Math.abs(m.X(t) - p.x); if (d < bd) { bd = d; bi = i; } }); if (bi >= 0) return { kind: 'col', id: 'c' + bi, i: bi }; }
      const t = m.ix(p.x); if (t < 0 || t > 1 || p.y < m.b.t || p.y > m.b.b) return null;
      const tt = Math.round(t * 100) / 100; return { kind: 't', id: 't' + tt, t: tt };
    }
    function pickL(p) {
      const m = cvL && cvL.map; if (!m) return null;
      if (m.kind === 'res') { const t = (p.x - m.b.l) / (m.b.r - m.b.l); if (t < 0 || t > 1) return null; const tt = Math.round(t * 100) / 100; return { kind: 't', id: 't' + tt, t: tt }; }
      return { kind: m.kind === 'c' ? 'cplot' : 'loss', id: m.kind };
    }

    /* ---------- Inspector ---------- */
    const insp = PG.inspector(L.insp, { explain, idle, same: (a, b) => a && b && a.kind === b.kind && a.id === b.id, onPin: () => drawAll() });
    const cName = () => (inv() ? 'c' : '3');
    const eqTex = () => (ext() ? 'u\'\' + c\\,u\' + k\\,u = 0' : `u'' + ${inv() ? 'c' : '3'}\\,u' + 225\\,u = 0`);
    const netTex = 'u_\\theta(t) = \\sum_{j=1}^{32} v_j \\tanh(w_j t + b_j) + c_0';
    function idle() {
      if (!R) return null;
      const it = R.nets[0].it;
      if (inv()) {
        const n = R.nets[0], tm = A.terms(n, R, 0), S = ext() ? EXT.prep.S : 1;
        return { kicker: 'Inverse problem', title: ext() ? 'Learn the damping of your spring' : 'Learn the damping from the measurements', color: C0('blue'),
          body: `A physics-informed neural network (PINN) is a network trained to fit the measurements <i>and</i> obey a known equation. Here the equation has an unknown number in it: the damping \\(c\\). It becomes one more parameter, learned by gradient descent alongside the weights, and only the equation term of the loss pulls on it. ${ext() ? `Time is rescaled to run from 0 to 1 (divided by ${F(S, 3)}), so the lab learns \\(cS\\) and reports \\(c\\).` : 'The start conditions u(0) = 1, u′(0) = 0 are known.'}`,
          tex: [eqTex(), `L = \\underbrace{\\tfrac1N\\textstyle\\sum_i (u_\\theta(t_i) - u_i)^2}_{\\text{data}} + \\lambda \\big(\\underbrace{\\tfrac1M\\textstyle\\sum_m r(\\tau_m)^2}_{\\text{equation}}${R.ic ? ' + L_{\\text{start}}' : ''}\\big)`],
          rows: [['Steps', it.toLocaleString('en-US')], ['Damping c now', F(ext() ? A.unscaleC(n.cc, S) : n.cc, 3) + (ext() ? '' : ' (true 3)')], ['Data term', F(tm.Ld, 4)], ['Equation term', F(tm.Lr, 4)], ['λ', String(R.lam)], ['Measurements N', R.data.t.length], ['Collocation points M', R.colloc.length]],
          foot: 'Hover or click the plot: a measurement, a collocation point ▲ at the bottom, or any time. Esc clears a pinned card.' };
      }
      const ta = A.terms(R.nets[0], R, 0), tb = A.terms(R.nets[1], R, 1);
      return { kicker: 'Forward problem', title: 'Two networks, the same measurements', color: C0('blue'),
        body: `Both networks have 32 tanh units and start from the same weights. <b>A</b> learns from the ${R.data.t.length} measurements only. <b>B</b> is a physics-informed neural network (PINN): it also pays, with weight \\(\\lambda\\), for breaking the equation at ${R.colloc.length} collocation points (times where the equation is checked; no measurement is needed there) and for missing the start conditions. Watch what each does to the right of the measured stretch.`,
        tex: [eqTex() + ',\\quad u(0)=1,\\; u\'(0)=0', netTex, `L_A = \\tfrac1N\\textstyle\\sum_i (u_\\theta(t_i)-u_i)^2`, `L_B = L_A + \\lambda\\,(L_{\\text{eq}} + L_{\\text{start}})`],
        rows: [['Steps', it.toLocaleString('en-US')], ['λ', String(R.lam)], ['A: data term', F(ta.Ld, 4)], ['A: equation (not trained on)', F(ta.Lr, 4)], ['B: data term', F(tb.Ld, 4)], ['B: equation term', F(tb.Lr, 4)], ['B: start term', F(tb.Lic, 4)], ['Error A / B', it ? `${F(A.exactRMSE(R.nets[0]), 3)} / ${F(A.exactRMSE(R.nets[1]), 3)}` : '–']],
        foot: 'Hover or click the plot: a measurement, a collocation point ▲ at the bottom, or any time. The networks are differentiated by hand (no automatic differentiation), as in section 9.4.' };
    }
    const C0 = n => `var(--p-${n})`;
    function explain(sel) {
      if (!R) return null;
      if (sel.kind === 'box') return boxCard(sel.id);
      if (sel.kind === 'loss' || sel.kind === 'cplot') return idle();
      const nets = inv() ? [[R.nets[0], 'network', 'blue']] : [[R.nets[0], 'A (data only)', 'orange']].concat(R.lam > 0 ? [[R.nets[1], 'B (with physics)', 'blue']] : []);
      const uu = v => (ext() ? F(v * EXT.prep.M, 3) : F(v, 3));
      if (sel.kind === 'm') {
        const i = sel.i, t = R.data.t[i], u = R.data.u[i], N = R.data.t.length;
        const rows = [['time', tLab(t, 3)], ['measured', uu(u)]].concat(ext() ? [] : [['exact', F(A.truth(t), 3)]]);
        nets.forEach(([n, name]) => { const e = P.evalNet(n, t)[0] - u; rows.push([name, `${uu(P.evalNet(n, t)[0])} (error ${uu(e)}, adds ${F(e * e / N, 5)} to the data term)`]); });
        return { kicker: 'Measurement ' + (i + 1) + ' of ' + N, title: 'What the data term sees', color: C0('gold'),
          body: `Each measurement adds its squared error, divided by \\(N = ${N}\\), to the data term. ${ext() ? '' : st.noise > 0 ? `It carries noise of standard deviation ${st.noise.toFixed(2)}, so a network that hits it exactly is fitting the noise.` : 'It is exact here (no noise).'}`,
          tex: `\\tfrac1N (u_\\theta(t_i) - u_i)^2`, rows };
      }
      if (sel.kind === 'col' || sel.kind === 't') {
        const t = sel.kind === 'col' ? R.colloc[sel.i] : sel.t, nb = nets[nets.length - 1][0], a = A.at(nb, t, R), Mc = R.colloc.length;
        const kk = R.k, cv = a.c;
        const rows = [['time', tLab(t, 3)]].concat(ext() ? [] : [['exact u', F(A.truth(t), 3)]]);
        nets.forEach(([n, name]) => { const z = A.at(n, t, R); rows.push([name, `u = ${uu(z.u)}, r = ${F(z.r, 4)}`]); });
        return { kicker: sel.kind === 'col' ? `Collocation point ${sel.i + 1} of ${Mc}` : 'One time', title: sel.kind === 'col' ? 'Where the equation is checked' : 'The equation at one time', color: C0('blue'),
          body: `The network's derivatives come in closed form: \\(u_\\theta' = \\sum_j v_j w_j (1-s_j^2)\\) and \\(u_\\theta'' = \\sum_j v_j w_j^2 (-2 s_j)(1-s_j^2)\\), with \\(s_j = \\tanh(w_j t + b_j)\\). Plug them into the equation: the residual \\(r\\) is zero where the network obeys the physics. ${sel.kind === 'col' ? `Here it adds \\(\\lambda r^2/M\\) to ${inv() ? 'the' : "B's"} loss.` : 'This time is not a collocation point unless it is marked ▲; the residual can be anything between them.'} Values for ${inv() ? 'the network' : nets.length > 1 ? 'B' : 'A'}${ext() ? ', in scaled time and displacement' : ''}:`,
          tex: `r(t) = \\frac{u'' + c\\,u' + k\\,u}{k} = \\frac{${T(a.d2, 2)} + ${T(cv, 2)}\\cdot(${T(a.du, 3)}) + ${T(kk, 1)}\\cdot(${T(a.u, 3)})}{${T(kk, 1)}} = ${T(a.r, 4)}`,
          rows, foot: sel.kind === 't' ? 'Arrow keys move the time marker when the plot has the focus.' : '' };
      }
      return null;
    }

    /* ---------- Inside the loss: block diagram with Replay ---------- */
    const ORDER_F = ['t', 'net', 'der', 'data', 'res', 'ic', 'sum', 'adam'];
    const order = () => (inv() ? ['t', 'net', 'der', 'c', 'data', 'res'].concat(R && R.ic ? ['ic'] : [], ['sum', 'adam']) : ORDER_F);
    let replayT = 0;
    function stopReplay() { clearInterval(replayT); replayT = 0; }
    function paintDiag() {
      if (!diag) return;
      if (st.mx === 'guess') { paintGuess(); return; }
      const ord = order(), sel = insp.pinned && insp.pinned.kind === 'box' ? 'pn' + insp.pinned.id : null;
      const dim = new Set(st.rev >= 0 ? ord.slice(st.rev + 1) : []);
      const D = PG.dg({ sel, dim, prefix: 'pn' });
      const nb = inv() ? R.nets[0] : R.nets[1], tm = A.terms(nb, R, inv() ? 0 : 1);
      let s = '';
      s += D.edge(96, 70, 118, 70, true) + D.edge(222, 70, 244, 70, true);
      s += D.edge(340, 70, 366, 30, true) + D.edge(340, 70, 366, 92, true) + (R.ic ? D.edge(340, 70, 366, 150, true) : '');
      s += D.edge(486, 30, 510, 90, true) + D.edge(486, 92, 510, 90, true) + (R.ic ? D.edge(486, 150, 510, 90, true) : '');
      s += D.edge(573, 112, 573, 150, true);
      s += `<path class="pg-e lit" d="M510 172 C 330 232 172 232 170 92" style="stroke-dasharray:5 4"/>`;
      s += D.node('t', 4, 50, 92, 40, 'slate', 'time t', 'measured, ▲');
      s += D.node('net', 118, 50, 104, 40, 'purple', 'network u(t)', '32 tanh units');
      s += D.node('der', 244, 50, 96, 40, 'purple', 'u′, u″', 'closed form');
      s += D.node('data', 366, 10, 120, 40, 'gold', 'data term', F(tm.Ld, 4));
      s += D.node('res', 366, 72, 120, 40, 'blue', 'equation term', F(tm.Lr, 4));
      if (R.ic) s += D.node('ic', 366, 130, 120, 40, 'teal', 'start term', F(tm.Lic, 4));
      s += D.node('sum', 510, 68, 126, 44, 'rose', 'L = data + λ(…)', F(tm.L, 4));
      s += D.node('adam', 510, 150, 126, 40, 'orange', 'Adam step', 'update θ' + (inv() ? ' and c' : ''));
      if (inv()) { s += D.node('c', 244, 130, 96, 40, 'green', 'damping c', F(ext() ? A.unscaleC(nb.cc, EXT.prep.S) : nb.cc, 3)); s += D.edge(340, 150, 366, 92, true, 1.6, 'green'); }
      s += D.lab(250, 222, 'repeat ' + A.STEPS.toLocaleString('en-US') + ' times', 's', 'middle');
      const rv = st.rev >= 0 ? `Step ${st.rev + 1} of ${ord.length}` : 'Click a box, or Replay to build the loss in order.';
      diag.innerHTML = `<div class="pn-bar"><button type="button" class="btn primary" data-act="replay">${replayT ? '<span aria-hidden="true">❚❚</span> Pause' : '<span aria-hidden="true">▶</span> Replay'}</button><button type="button" class="btn" data-act="prev" aria-label="Previous box">‹</button><button type="button" class="btn" data-act="next" aria-label="Next box">›</button><span>${rv}</span></div>`
        + D.svg(230, s, `What ${inv() ? 'the network' : 'network B'} pays for: the data term, the equation term${R.ic ? ', the start term' : ''}, summed and minimized by Adam`)
        + `<p class="pg-note">Numbers are for ${inv() ? 'the network' : 'B, the physics-informed network'}, now. ${inv() ? '' : 'A uses only the data term.'}</p>`;
    }
    function onPanelBtn(e) {
      const b = e.target.closest('[data-act]'); if (!b) return;
      const ord = order(), act = b.dataset.act;
      if (act === 'guess') return;
      if (act === 'replay') {
        if (replayT) { stopReplay(); paintDiag(); return; }
        st.rev = -1; replayStep();
        replayT = setInterval(() => { if (st.rev >= ord.length - 1 || dead) { stopReplay(); paintDiag(); return; } replayStep(); }, PG.reduced() ? 10 : 2200);
        if (PG.reduced()) { stopReplay(); st.rev = ord.length - 1; showRev(); }
        return;
      }
      stopReplay();
      st.rev = Math.max(0, Math.min(ord.length - 1, (st.rev < 0 ? (act === 'next' ? -1 : ord.length) : st.rev) + (act === 'next' ? 1 : -1)));
      showRev();
    }
    function replayStep() { st.rev++; showRev(); }
    function showRev() { const id = order()[st.rev]; insp.pin({ kind: 'box', id }); paintDiag(); }
    function onBox(id) {
      if (!id.startsWith('pn')) return;
      stopReplay(); const k = id.slice(2); st.rev = order().indexOf(k);
      insp.toggle({ kind: 'box', id: k }); paintDiag();
    }
    function boxCard(id) {
      const nb = inv() ? R.nets[0] : R.nets[1], tm = A.terms(nb, R, inv() ? 0 : 1), N = R.data.t.length, Mc = R.colloc.length;
      const a = A.at(nb, tSel, R);
      const cards = {
        t: { kicker: 'Input', title: 'Two kinds of times', color: C0('slate'), body: `The network takes a time and returns a displacement. It is asked about two sets of times: the ${N} <b>measurement</b> times, where a value is known, and the ${Mc} <b>collocation</b> points spread over [0, 1], where nothing is measured but the equation must hold. Collocation points cost nothing to add: no experiment is needed.`, rows: [['measurements N', N], ['collocation points M', Mc]] },
        net: { kicker: 'Model', title: 'A small tanh network', color: C0('purple'), body: 'One hidden layer of 32 tanh units. Every unit is a smooth step; adding them with weights can draw a smooth curve. Smooth matters: the equation needs the second derivative.', tex: netTex, rows: [['u at t = ' + tSel.toFixed(2), F(a.u, 4)], ['parameters θ', 3 * 32 + 1 + (inv() ? ' + c' : '')]] },
        der: { kicker: 'Derivatives', title: 'u′ and u″ by hand', color: C0('purple'), body: 'The derivative of tanh is \\(1 - \\tanh^2\\), so both derivatives have a closed form. Libraries such as PyTorch get the same numbers by automatic differentiation.', tex: [`u_\\theta'(t) = \\sum_j v_j w_j (1 - s_j^2)`, `u_\\theta''(t) = \\sum_j v_j w_j^2\\,(-2 s_j)(1 - s_j^2),\\quad s_j = \\tanh(w_j t + b_j)`], rows: [['t', tSel.toFixed(2)], ['u′', F(a.du, 4)], ['u″', F(a.d2, 4)]] },
        c: { kicker: 'Unknown', title: 'The damping is a parameter too', color: C0('green'), body: 'In the inverse problem \\(c\\) starts at 0 and is updated by Adam like any weight. Only the equation term depends on it, so its gradient is the residual times \\(u\'\\):', tex: `\\frac{\\partial L}{\\partial c} = \\frac{2\\lambda}{M}\\sum_m r(\\tau_m)\\,\\frac{u_\\theta'(\\tau_m)}{k}`, rows: [['c now', F(ext() ? A.unscaleC(nb.cc, EXT.prep.S) : nb.cc, 4)]].concat(ext() ? [] : [['true c', '3']]) },
        data: { kicker: 'Loss part 1', title: 'Data term', color: C0('gold'), body: 'The mean squared error on the measurements: the only thing an ordinary network is trained on.', tex: `L_{\\text{data}} = \\frac1N\\sum_{i=1}^{N} (u_\\theta(t_i) - u_i)^2 = ${T(tm.Ld, 5)}` },
        res: { kicker: 'Loss part 2', title: 'Equation term', color: C0('blue'), body: 'The mean squared residual at the collocation points. It is zero only for curves that obey the equation, so it fills the gaps between measurements with physics. The residual is divided by k to put it on the scale of u.', tex: `L_{\\text{eq}} = \\frac1M\\sum_{m=1}^{M} \\Big(\\frac{u'' + c\\,u' + k\\,u}{k}\\Big)^2_{t=\\tau_m} = ${T(tm.Lr, 5)}` },
        ic: { kicker: 'Loss part 3', title: 'Start term', color: C0('teal'), body: 'The equation alone has a whole family of solutions; the start conditions pick one: released from u = 1 at rest.', tex: `L_{\\text{start}} = (u_\\theta(0) - 1)^2 + u_\\theta'(0)^2 = ${T(tm.Lic, 5)}` },
        sum: { kicker: 'Total', title: 'One number to minimize', color: C0('rose'), body: `λ sets how much the physics counts against the data. With λ = 0 the network is an ordinary one; with a large λ it obeys the equation but may ignore the measurements.`, tex: `L = L_{\\text{data}} + \\lambda\\,(L_{\\text{eq}}${R.ic ? ' + L_{\\text{start}}' : ''}) = ${T(tm.Ld, 4)} + ${R.lam}\\cdot(${T(tm.Lr, 4)}${R.ic ? ' + ' + T(tm.Lic, 4) : ''}) = ${T(tm.L, 4)}` },
        adam: { kicker: 'Training', title: 'Adam, 30,000 steps', color: C0('orange'), body: 'Each step computes the gradient of L with respect to every weight (and c), then moves them with Adam. The learning rate decays from 0.01 to 0.0005.', tex: `\\theta \\leftarrow \\theta - \\eta_t\\,\\frac{\\hat m_t}{\\sqrt{\\hat v_t} + \\epsilon}`, rows: [['steps done', R.nets[0].it.toLocaleString('en-US')], ['learning rate now', F(P.lr(Math.max(1, R.nets[0].it)), 5)]] }
      };
      return cards[id] || idle();
    }

    /* ---------- Guess first ---------- */
    function guessQ() {
      if (inv()) return ext() ? null : { q: 'Where will the damping estimate end up after training? (The true value is c = 3.)', opts: [['near', 'Within 10% of 3', 'green'], ['far', 'More than 10% off', 'rose']] };
      return { q: 'After training, which network will be closer to the exact motion over the whole second?', opts: [['A', 'A, data only', 'orange'], ['B', 'B, with physics', 'blue'], ['same', 'About the same', 'slate']] };
    }
    function truthAnswer() {
      if (inv()) return Math.abs(R.nets[0].cc - P.C) <= 0.3 ? 'near' : 'far';
      const ea = A.exactRMSE(R.nets[0]), eb = A.exactRMSE(R.nets[1]);
      return Math.max(ea, eb) / Math.max(1e-9, Math.min(ea, eb)) < 1.5 ? 'same' : ea < eb ? 'A' : 'B';
    }
    function paintGuess() {
      if (!diag || st.mx !== 'guess' || !R) return;
      const g = guessQ();
      if (!g) { diag.innerHTML = '<div class="pn-guess"><p class="pg-note">With your own table there is no known answer to guess. Switch to the spring of section 9.4 or the made-up spring, or use Classic.</p></div>'; return; }
      const done = A.finished(R);
      let verdict = '';
      if (st.guess != null && done) {
        const ans = truthAnswer(), ok = ans === st.guess, name = g.opts.find(o => o[0] === ans)[1];
        verdict = `<b class="${ok ? 'ok' : 'no'}">${ok ? 'Right.' : 'Not this time.'}</b> The answer: ${esc(name)}. ` + (inv() ? `The estimate is c = ${F(R.nets[0].cc, 3)}.` : `Errors: A ${F(A.exactRMSE(R.nets[0]), 3)}, B ${F(A.exactRMSE(R.nets[1]), 3)}.`) + ' Change a setting, then guess again.';
      } else if (st.guess != null) verdict = 'Training…';
      else verdict = 'Set the sliders, then pick an answer. Training starts when you do.';
      diag.innerHTML = `<div class="pn-guess">${PG.guessCard({ question: esc(g.q), options: g.opts, score: st.score })}<p class="pn-verdict" aria-live="polite">${verdict}</p></div>`;
      diag.querySelectorAll('[data-guess]').forEach(b => {
        if (st.guess != null) { b.disabled = true; if (b.dataset.guess === st.guess) b.setAttribute('aria-pressed', 'true'); }
        b.onclick = () => { if (st.guess != null) return; st.guess = b.dataset.guess; paintGuess(); playT = setTimeout(() => run.play(), 50); };
      });
    }
    function guessNudge() { if (diag) { const v = diag.querySelector('.pn-verdict'); if (v) v.innerHTML = '<b class="no">Guess first:</b> pick an answer above, and training starts.'; } }
    function reveal() {
      if (st.mx !== 'guess' || st.guess == null) return;   // a nudge to guess first stays on screen
      if (!A.finished(R) || st._scored === R) { paintGuess(); return; }
      st._scored = R; st.score[1]++; if (truthAnswer() === st.guess) st.score[0]++;
      paintGuess();
    }

    /* ---------- Your data ---------- */
    function pickData(v) {
      if (v === 'own' && !(EXT && !EXT.meta.sample)) {
        const m = PG.data.recall('pinn');
        if (m && m.text && useTable(m)) return;
        selData.set(st.d, true); openData(); return;
      }
      if (v === 'spring') { loadSpring(); return; }
      st.d = 'sim'; EXT = null; newRun();
    }
    function loadSpring() {
      const s = SAMPLES[0];
      PG.data.sample(s).then(text => { if (!dead) useTable({ name: s.name, text, spec: s.spec, sample: s.id, cite: s.cite }); }, () => { extMsg = 'The made-up spring could not be loaded.'; st.d = 'sim'; selData.set('sim', true); newRun(); });
    }
    // a table → (time, displacement) in its own units → the lab's scaled problem; the inverse problem, since c is unknown
    function useTable(meta, built) {
      const b = built || PGA.data.build(PGA.data.parse(meta.text), Object.assign({ maxRows: 120, seed: 1 }, meta.spec, { kind: 'target' }));
      if (b.error) { extMsg = b.error; return false; }
      const [ax, at] = b.axes, tt = b.X.map(p => PGA.data.unscale(ax, p[0])), uu = b.X.map(p => PGA.data.unscale(at, p[1]));
      const prep = A.prepare(tt, uu);
      if (prep.error) { extMsg = prep.error; st.d = 'sim'; if (selData) selData.set('sim', true); EXT = null; newRun(); return true; }
      EXT = { meta, prep, names: [ax.name, at.name] };
      st.d = meta.sample || 'own'; if (selData) selData.set(st.d, true);
      if (b.notes && b.notes.length) extMsg = b.notes.join(' ');
      if (st.pr !== 'inv') { st.pr = 'inv'; st.lo = 'c'; segLo.set('c', true); if (st.lamI === 0) { st.lamI = 4; sLam.set(4, true); } }
      insp.pin(null); newRun(); if (diag) paintDiag();
      return true;
    }
    function openData(file) {
      PG.data.open({
        host: body, kind: 'target', file, labels: { target: 'Displacement (vertical axis)', x: 'Time' },
        title: 'The lab needs a time column and a displacement column, of a motion that swings through 0 (equilibrium at 0).',
        samples: SAMPLES, maxRows: 120,
        current: EXT && !file ? Object.assign({ remembered: !EXT.meta.sample && !!PG.data.recall('pinn') }, EXT.meta) : null,
        onUse: (b, meta) => {
          if (!meta.sample) { if (meta.remembered) { if (!PG.data.remember('pinn', meta)) extMsg = 'This browser would not store the table; it stays until you leave the page.'; } else PG.data.forget('pinn'); }
          const s = SAMPLES.find(x => x.id === meta.sample); if (s) meta.cite = s.cite;
          if (!useTable(meta, b)) { paintSrc(); }
        }
      });
    }
    function exportCSV() {
      const d = R.data, head = ext() ? EXT.names : ['time_s', 'displacement'];
      const rows = Array.from(d.t, (t, i) => (ext() ? [EXT.prep.t0 + t * EXT.prep.S, d.u[i] * EXT.prep.M] : [t, d.u[i]]).map(v => +v.toPrecision(6)));
      PG.data.download(ext() ? 'pinn-your-measurements.csv' : 'pinn-measurements.csv', PGA.data.toCSV(head, rows));
    }
    const offDrop = HAS_DATA ? PG.data.dropTarget(L.stage, f => openData(f)) : () => {};

    /* ---------- link ---------- */
    function save() {
      api.save({ pr: st.pr === 'inv' ? 'inv' : null, mx: st.mx === 'classic' ? null : st.mx, d: st.d === 'sim' ? null : st.d, lam: st.lamI, nc: st.nc,
        nd: ext() ? null : st.nd, reach: ext() ? null : st.reach, noise: ext() ? null : st.noise, lo: st.lo, ex: st.show.exact ? null : 0 });
    }

    /* ---------- start ---------- */
    buildStage();
    if (st.d === 'own') {
      const m = HAS_DATA && PG.data.recall('pinn');
      if (!(m && m.text && useTable(m))) { extMsg = 'Your own table is not part of the link and was not remembered in this browser, so the lab opened the spring of section 9.4.'; st.d = 'sim'; if (selData) selData.set('sim', true); newRun(); }
    } else if (st.d === 'spring') { newRun(); loadSpring(); }
    else newRun();
    if (diag) paintDiag();
    const offR = PG.onResize(L.stage, () => drawAll());
    const offT = PG.onTheme(() => drawAll());

    api.about(`<h2>How to use this lab</h2>
<ul><li><b>Pick a problem.</b> <i>Forward</i>: the damping is known and you want the motion. Two networks learn from the same few measurements; only B (blue) is told the equation. <i>Inverse</i>: the damping \\(c\\) is unknown, and one network learns it together with the motion.</li>
<li><b>Train.</b> Train runs 30,000 Adam steps (a few seconds); Step runs 100. The tiles give the error of each network against the exact motion over the whole second, not just where you measured.</li>
<li><b>Inspect.</b> Hover or click the plot: a measurement shows its share of the data term, a collocation point ▲ or any time shows the equation residual worked out with the network's own u, u′ and u″.</li>
<li><b>Lower panel.</b> <i>Residual</i> shows where each network breaks the equation, <i>Loss</i> the loss terms during training, <i>Damping c</i> the estimate as it is learned.</li>
${HAS_DATA ? '<li><b>Your data.</b> “Your data…” opens a table with a time column and a displacement column (a comma-separated values, CSV, file, dropped on the plot or pasted). The lab rescales time to [0, 1], reads the stiffness from the zero crossings, and learns the damping. The table is read in your browser and never uploaded.</li>' : ''}</ul>
<h2>Things to try</h2>
<ul><li>Forward, λ = 0: both networks are the same, and past the last measurement they guess. Now set λ = 1.</li>
<li>Forward, 2 collocation points: the equation is checked at only two times. How many does B need?</li>
<li>Forward, λ = 10: does B still go through the measurements? Compare the loss terms in the Loss panel.</li>
<li>Inverse, noise 0.2 and 5 measurements: how close does c get? Then measure only up to 0.3 s.</li>
<li>Guess first: predict before you train, and keep score.</li></ul>
<p>The model and training are those of section 9.4: the same network, loss and hand-written gradients.</p>`);

    return { destroy() { dead = true; stopAll(); offR(); offT(); offDrop(); offU(); offL(); insp.destroy(); modeBar.destroy(); } };
  });
})();
