/* Bayesian inference and sampling lab (#play-bayes), three modes in one lab:
     Updating   a coin (Beta–Binomial) or a mean with known noise (Normal–Normal), one observation at a time
     GP         Gaussian process regression: kernels, hyperparameters, marginal likelihood, samples, covariance map
     MCMC       Metropolis–Hastings, Gibbs, Hamiltonian Monte Carlo and Langevin on 2-D targets, scrub any proposal
   Every Inspector number comes from the objects in bayes-algo.js that also draw the picture. */
(function () {
  'use strict';
  const M = window.PGM, A = window.PGA.bayes, F = PG.fmt;
  const T = Object.assign({}, PG.tex, { n: (x, d) => (x == null || Number.isNaN(x) ? '\\mathrm{n/a}' : PG.tex.n(x, d)) });
  const num = (v, d) => (v != null && v !== '' && isFinite(+v) ? +v : d);
  const logS = (lo, hi) => ({ min: Math.round(Math.log10(lo) * 40), max: Math.round(Math.log10(hi) * 40), map: v => +Math.pow(10, v / 40).toPrecision(3), unmap: v => Math.round(Math.log10(v) * 40) });
  // the explain modes (top tab bar, link parameter mx). They work in each of the three topics (rail, link parameter mode).
  const MX = [
    ['classic', 'Classic', 'The lab as it was: the pictures and the Inspector'],
    ['detective', 'Detective', 'Bayes\' rule (or the sampler\'s accept test) as a block diagram with the real numbers, and how the numbers add up'],
    ['story', 'Storyteller', 'Replay the computation one observation (or one sampler stage) at a time'],
    ['guess', 'Guess first', 'Predict the update, the posterior mean or the accept/reject decision before the answer shows']
  ];
  const esc = PG.esc;
  // a number given by its log: the value when it is readable, else exp(log)
  const fv = lg => (lg == null || Number.isNaN(lg) ? '–' : !isFinite(lg) ? (lg > 0 ? '∞' : '0') : Math.abs(lg) < 6.9 ? PG.fmt(Math.exp(lg), 3) : `exp(${PG.fmt(lg, 2)})`);
  const tv = lg => (!isFinite(lg) ? (lg > 0 ? '\\infty' : '0') : Math.abs(lg) < 6.9 ? PG.tex.n(Math.exp(lg), 4) : `e^{${PG.tex.n(lg, 3)}}`);

  PG.register('bayes', function (body, api) {
    const P = api.params;
    const st = { mode: ['update', 'gp', 'mcmc'].includes(P.mode) ? P.mode : 'update', seed: num(P.seed, 1),
      mx: MX.some(x => x[0] === P.mx) ? P.mx : 'classic', guess: null, score: { update: [0, 0], gp: [0, 0], mcmc: [0, 0] } };
    const L = PG.layout(body);
    const grow = PG.grow(body, { stick: st.mx === 'classic' });   // no scrolling inside; in an explain mode the stage grows with its panel
    if (!document.getElementById('by-style')) {
      const s = document.createElement('style'); s.id = 'by-style';
      s.textContent = '.by-rail{display:flex;flex-direction:column;gap:.75em}'
        + '.pg-stage.by-rows{grid-template-rows:minmax(0,1.7fr) minmax(0,1fr)}'
        + '.pg-stage.by-gp{grid-template-columns:minmax(0,1.65fr) minmax(0,1fr);grid-template-rows:minmax(0,1fr) minmax(0,1fr)}.pg-stage.by-gp .by-main{grid-row:1/3}'
        + '.by-sw{font:700 1em var(--ui);color:var(--c);white-space:nowrap}'
        // an explain mode: the main picture at a fixed height, the panel under it; the small pictures rest
        + '.pg-stage.by-mx{grid-template-columns:minmax(0,1fr)!important;grid-template-rows:20em auto!important;align-content:start}.pg-stage.by-mx .by-small{display:none}.pg-stage.by-mx .by-main{grid-row:auto}'
        + '.by-hint{font-size:.88em;color:var(--ink-2);margin:0 0 .45em;line-height:1.4}.by-cap{min-height:4.25em;margin:.1em 0 .3em;line-height:1.4;font-size:.95em}'
        + '.by-bar2{display:flex;gap:.4em;align-items:center;flex-wrap:wrap;margin:.1em 0 .4em}.by-bar2 span{font:600 .85em var(--ui);color:var(--ink-2)}'
        + '.by-gv{min-height:4.4em}.by-gv .btn{margin-left:.4em}.pg-guess .by-gx{font-size:.95em;line-height:1.45;margin:.3em 0 .6em}.by-mono{font-family:var(--mono);font-size:.92em}'
        + '.by-ta{width:100%;box-sizing:border-box;min-height:4.6em;resize:vertical;font:500 .86em/1.4 var(--mono);color:var(--ink);background:var(--surface);border:1px solid var(--line);border-radius:6px;padding:.4em .5em}'
        + '@media (max-width:760px){.pg-stage.by-rows,.pg-stage.by-gp{grid-template-columns:minmax(0,1fr);grid-template-rows:auto}.pg-stage.by-gp .by-main{grid-row:auto}.pg-stage .pg-cv.by-small{min-height:60vw}.pg-stage.by-mx{grid-template-rows:72vw auto!important}.pg-stage.by-mx .pg-cv{min-height:0}}';
      document.head.appendChild(s);
    }
    const gMode = PG.ui.group(L.rail, 'Topic', { lead: true });
    PG.ui.seg(gMode, { value: st.mode, options: [['update', 'Updating'], ['gp', 'Gaussian process'], ['mcmc', 'MCMC sampling']], onChange: v => { st.mode = v; mount(); } });
    const modeBar = PG.modes(body, MX, st.mx, v => setMx(v));
    const railBox = PG.el(L.rail, 'div', 'by-rail');
    let cur = null, offs = [], Q = {}, mountedOnce = false;
    // each topic keeps its settings and its data (observations, points, the chain) while the student visits another
    //   topic, so coming back finds them as they were (Codex review, Dec 2026)
    const keep = {}; let curMode = null, RS = null;
    const mxOn = () => st.mx !== 'classic';
    const insp = PG.inspector(L.insp, {
      idle: () => (cur ? (mxOn() ? cur.mxIdle() : cur.idle()) : null),
      explain: sel => {
        if (!cur) return null;
        if (sel.kind === 'box') return (mxOn() && cur.card(sel.id)) || cur.mxIdle();
        return mxOn() ? cur.mxIdle() : cur.explain(sel);   // a hover or pin left over from Classic
      },
      onPin: () => cur && cur.draw()
    });
    // link updates are coalesced: browsers limit how often the address can change
    let saveT = 0, lastSaved = '';
    function save() { clearTimeout(saveT); saveT = setTimeout(() => { if (!cur) return; const o = Object.assign({ mode: st.mode, seed: st.seed }, cur.params()); if (st.mx !== 'classic') o.mx = st.mx; const k = JSON.stringify(o); if (k !== lastSaved) { lastSaved = k; api.save(o); } }, 350); }
    function mount() {
      if (cur) { if (cur.snap && curMode) keep[curMode] = Object.assign({ params: cur.params() }, cur.snap()); cur.destroy(); }
      cur = null; stopStory(); dp = null; st.guess = null;
      offs.forEach(f => f()); offs = [];
      railBox.innerHTML = ''; L.stage.innerHTML = ''; L.stage.className = 'pg-stage';
      insp.pin(null); insp.hover(null);
      RS = keep[st.mode] || null;
      Q = RS ? RS.params : !mountedOnce && (P.mode || 'update') === st.mode ? P : {}; mountedOnce = true;
      cur = (st.mode === 'gp' ? mountGP : st.mode === 'mcmc' ? mountMCMC : mountUpdate)();
      curMode = st.mode; RS = null;
      stageMx(); cur.onMx();
      save(); cur.draw(); renderMx(); insp.refresh();
    }

    /* ---------- the explain modes: the panel under the picture, the replay timer, the guess ---------- */
    let dp = null, storyT = 0, mxT = 0;
    function stageMx() {
      L.stage.classList.toggle('by-mx', mxOn());
      if (mxOn() && !dp) {
        dp = PG.dpanel(L.stage, { onBox: id => { if (cur) cur.box(id); }, onHover: id => insp.hover(id ? { kind: 'box', id } : null) });
        dp.addEventListener('click', e => {
          const g = e.target.closest('[data-guess]'), a = e.target.closest('[data-act]');
          if (g && dp.contains(g) && cur) cur.guess(g.dataset.guess); else if (a && dp.contains(a) && cur) cur.act(a.dataset.act);
        });
      }
      if (!mxOn() && dp) { dp.remove(); dp = null; }
    }
    function renderMx() {
      clearTimeout(mxT); mxT = 0;
      if (!dp || !cur || !mxOn()) return;
      dp.innerHTML = `<p class="by-hint">${MX.find(x => x[0] === st.mx)[2]}.</p>` + cur.panel();
    }
    // while a runner plays, the panel is redrawn at most about three times a second
    const renderSoon = () => { if (!mxT) mxT = setTimeout(() => { mxT = 0; renderMx(); }, 350); };
    function stopStory() { clearInterval(storyT); storyT = 0; }
    // the replay: tick() moves one step and returns false at the end; reduced motion runs to the end at once
    function playStory(tick) {
      stopStory();
      if (PG.reduced()) { for (let i = 0; i < 5000 && tick(true) !== false; i++); if (cur) cur.draw(); renderMx(); insp.refresh(); return; }
      storyT = setInterval(() => { if (!dp || !dp.offsetParent) { stopStory(); return; } if (tick() === false) { stopStory(); renderMx(); } }, 900);
      if (tick() === false) stopStory();
      renderMx();
    }
    function setMx(v) {
      stopStory();
      st.mx = v; st.guess = null; modeBar.set(v); grow.stick(v === 'classic');
      insp.pin(null); insp.hover(null);
      stageMx(); if (cur) { cur.onMx(); cur.draw(); }
      renderMx(); save(); insp.refresh();
    }
    const head = (t, extra) => `<p class="pg-dh">${t}${extra ? ` <span>· ${extra}</span>` : ''}</p>`;
    const bar2 = (n, label) => `<div class="by-bar2"><button type="button" class="btn primary" data-act="play">${storyT ? 'Pause' : 'Replay'}</button><button type="button" class="btn" data-act="back">‹ Step</button><button type="button" class="btn" data-act="fwd">Step ›</button><button type="button" class="btn" data-act="reset">Reset</button><span>${label}</span></div>`;
    const verdict = (ok, html) => `<div class="pg-verdict by-gv" style="--c:var(--p-${ok == null ? 'slate' : ok ? 'green' : 'rose'})">${html}</div>`;
    // the guess card over the answer, which is laid out but invisible, so the reveal keeps the height
    const guessWrap = (answer, card) => `<div class="pg-gwrap"><div class="pg-ghide" aria-hidden="true" inert>${answer}</div>${card}</div>`;
    const scoreOf = () => st.score[st.mode];
    // horizontal stacked bars that add up: rows [{ label, parts: [[value, color, name, id]], total, own }]
    // rows share one scale unless a row sets own (its own units, e.g. weights that sum to 1)
    function stackSvg(rows, title) {
      const D = PG.dg({ sel: selBox() }), x0 = 150, x1 = 440, H = 26 + rows.length * 40;
      const tot = r => r.parts.reduce((s, p) => s + Math.max(0, p[0]), 0);
      const mx = Math.max(1e-12, ...rows.filter(r => !r.own).map(tot));
      let h = D.lab(8, 14, title, 'h', 'start');
      rows.forEach((r, i) => {
        const y = 26 + i * 40, m = r.own ? Math.max(1e-12, tot(r)) : mx; let x = x0;
        h += D.lab(8, y + 15, r.label, '', 'start');
        r.parts.forEach(([v, c, nm, id]) => { const w = Math.max(0, (x1 - x0) * v / m); h += D.node(id, x, y, Math.max(w, 0.5), 22, c, w > 46 ? nm : ''); x += w; });
        h += D.lab(x + 6, y + 15, r.total, 's', 'start');
      });
      return D.svg(H, h, title);
    }
    // a column chart of signed terms that add up to a total (the last column): terms [[value, label, color, id]]
    function colSvg(terms, total, title, foot) {
      const D = PG.dg({ sel: selBox() }), H = 150, top = 30, bot = 112, n = terms.length + 1, cw = Math.min(110, 600 / n), x0 = 20;
      const fin = terms.map(t => t[0]).concat([total[0]]).filter(isFinite), mx = Math.max(1e-12, ...fin.map(Math.abs)), pos = fin.some(v => v > 0), neg = fin.some(v => v < 0);
      const zero = pos && neg ? (top + bot) / 2 : pos ? bot : top, sc = (pos && neg ? (bot - top) / 2 : bot - top) / mx;
      let h = D.lab(8, 14, title, 'h', 'start') + `<line x1="${x0 - 6}" x2="${x0 + n * cw}" y1="${zero}" y2="${zero}" stroke="var(--line)"/>`;
      terms.concat([total]).forEach(([v, lb, c, id], i) => {
        const x = x0 + i * cw + 3, w = cw - 6, hh = isFinite(v) ? Math.max(0.8, Math.abs(v) * sc) : 0, y = v >= 0 ? zero - hh : zero;
        h += `<g class="pg-n pg-c-${c}${selBox() === id ? ' on' : ''}" data-id="${id}"><rect x="${x}" y="${y}" width="${w}" height="${hh}" rx="2"/></g>` + D.lab(x + w / 2, bot + 14, lb, 's');
        if (i === n - 1) h += D.lab(x + w / 2, (v >= 0 ? y - 5 : zero - 5), PG.fmt(v, 2), '', 'middle', c);
      });
      h += D.lab(8, H - 6, foot, 's', 'start');
      return D.svg(H, h, title);
    }
    const selBox = () => { const a = insp.pinned; return a && a.kind === 'box' ? a.id : null; };
    let refT = 0;
    const refreshSoon = () => { if (!refT) refT = setTimeout(() => { refT = 0; insp.refresh(); }, 350); };
    const listen = (c, h) => offs.push(PG.pointer(c.el, h));
    let dsoon = 0; const drawSoon = () => { cancelAnimationFrame(dsoon); dsoon = requestAnimationFrame(() => cur && cur.draw()); };
    const sw = (c, t) => `<span class="by-sw" style="--c:${c}">${t}</span>`;
    // a curve of y = f(x) over the view
    function curve(ctx, v, xs, ys, col, lw, dash) { ctx.beginPath(); let on = false; xs.forEach((x, i) => { const y = ys[i]; if (!isFinite(y)) { on = false; return; } const py = Math.max(-40, Math.min(v.h + 40, v.Y(y))); on ? ctx.lineTo(v.X(x), py) : ctx.moveTo(v.X(x), py); on = true; }); ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.setLineDash(dash || []); ctx.stroke(); ctx.setLineDash([]); }
    function fillUnder(ctx, v, xs, ys, col, a, b) { ctx.beginPath(); let first = true; xs.forEach((x, i) => { if (a != null && (x < a || x > b)) return; const py = Math.max(-40, v.Y(Math.min(ys[i], 1e6))); if (first) { ctx.moveTo(v.X(x), v.Y(0)); first = false; } ctx.lineTo(v.X(x), py); }); ctx.lineTo(v.X(a != null ? Math.min(b, xs[xs.length - 1]) : xs[xs.length - 1]), v.Y(0)); ctx.closePath(); ctx.fillStyle = col; ctx.fill(); }
    function vline(ctx, v, x, col, dash, lw, label, top) { const px = v.X(x); ctx.beginPath(); ctx.moveTo(px, top || 18); ctx.lineTo(px, v.Y(0)); ctx.strokeStyle = col; ctx.lineWidth = lw || 1.6; ctx.setLineDash(dash || []); ctx.stroke(); ctx.setLineDash([]); if (label) PG.text(ctx, label, px + 3, (top || 18) + 6, { size: 10.5, bold: true, halo: true, color: col }); }

    /* ================= (a) Updating: Beta–Binomial and Normal–Normal ================= */
    function mountUpdate() {
      const s = { model: Q.um === 'normal' ? 'normal' : 'coin', a: num(Q.a, 2), b: num(Q.b, 2), p: num(Q.p, 0.7), level: num(Q.lv, 0.95), mu0: num(Q.mu0, 0), tau0: num(Q.tau0, 1.5), sig: num(Q.nsd, 1), mu: num(Q.mu, 1.4) };
      let data = [], hist = [], r = M.rng(st.seed * 101 + 7);
      const MAXN = 1000;
      // explain modes: θ* (the point Bayes' rule is evaluated at in Detective; null: the posterior mean), the replay step
      // (observations used), and the guessing round (a batch of new observations kept out of the data until the guess)
      const X2 = { th: null, rev: 0, lastN: 0, batch: null, res: null };
      const post = (k) => (s.model === 'coin' ? A.coinPosterior(s.a, s.b, data.slice(0, k == null ? data.length : k), s.level) : A.normalPosterior(s.mu0, s.tau0, s.sig, data.slice(0, k == null ? data.length : k), s.level));
      function rebuildHist() { hist = []; for (let t = 0; t <= data.length; t++) hist.push(post(t)); X2.res = null; st.guess = null; if (X2.batch && X2.batch.model !== s.model) X2.batch = null; }
      function add(v) { if (data.length >= MAXN) return false; data.push(v); hist.push(post()); refresh(); return true; }
      function refresh() {
        if (data.length !== X2.lastN) { X2.lastN = data.length; if (st.mx === 'story') { stopStory(); X2.rev = data.length; } }
        X2.rev = Math.min(X2.rev, data.length);
        save(); metrics(); draw();
        if (runner && runner.playing()) { refreshSoon(); renderSoon(); } else { renderMx(); insp.refresh(); }
      }
      const draw1 = () => (s.model === 'coin' ? (r() < s.p ? 1 : 0) : s.mu + s.sig * r.normal());
      const g0 = PG.ui.group(railBox, 'Model');
      PG.ui.seg(g0, { value: s.model, options: [['coin', 'Coin (Beta–Binomial)'], ['normal', 'Mean (Normal–Normal)']], onChange: v => { s.model = v; data = []; X2.th = null; rebuildHist(); controls(); insp.pin(null); refresh(); } });
      const gP = PG.ui.group(railBox, 'Prior'), gD = PG.ui.group(railBox, 'Data'), gY = PG.ui.group(railBox, 'Your data');
      const met = PG.ui.metrics(railBox, ['Observations', 'Posterior mean', 'Interval width']);
      const runner = PG.runner(PG.ui.group(railBox, 'Run', { run: true }), { playLabel: 'Play stream', stepLabel: 'One more', speeds: [['Slow', 0.12], ['Fast', 0.5], ['Faster', 3]], speed: 0,
        step: () => { stopStory(); return add(draw1()); }, reset: () => { data = []; r = M.rng(st.seed * 101 + 7); rebuildHist(); insp.pin(null); refresh(); },
        draw: () => {}, done: () => { renderMx(); insp.refresh(); }, toEnd: () => { for (let i = 0; i < 100; i++) if (!add(draw1())) break; }, visible: () => main.visible() });
      const streamNote = PG.ui.note(railBox, 'The stream draws observations from the true value you set; the model does not know it.');
      // your own observations: a list typed or pasted into a text box (read here in the browser, never sent anywhere)
      function ownData() {
        gY.innerHTML = ''; PG.el(gY, 'h3', 'pg-gh', 'Your data');
        const id = PG.id('by-own'), coin = s.model === 'coin';
        const box = PG.el(gY, 'div', 'ctl');
        box.innerHTML = `<label for="${id}">${coin ? 'Your flips: H and T (or 1 and 0)' : 'Your numbers, separated by spaces or commas'}</label><textarea id="${id}" class="by-ta" rows="3" spellcheck="false" placeholder="${coin ? 'H T T H H H T H' : '0.8, 1.4, 0.3, 1.1'}"></textarea>`;
        const ta = box.querySelector('textarea'), msg = PG.ui.note(gY, coin ? 'They replace the data above, in order. Nothing leaves your browser.' : 'They replace the data above, in order. The plot shows −5 to 5, so use numbers on about that scale (for example, subtract a reference value and divide by a unit). Nothing leaves your browser.');
        PG.ui.buttons(gY, [{ label: 'Use these', primary: true, onClick: () => {
          const o = A.parseObs(ta.value, coin ? 'coin' : 'mean', MAXN);
          if (!o.values.length) { msg.textContent = o.bad.length ? `Nothing could be read: ${o.bad.slice(0, 5).join(', ')}${o.bad.length > 5 ? ', …' : ''}.` : 'Type or paste some observations first.'; return; }
          stopStory(); runner.stop(); data = o.values.slice(); X2.th = null; rebuildHist(); insp.pin(null); refresh();
          const h = coin ? data.reduce((a, v) => a + v, 0) : 0;
          msg.textContent = (coin ? `Using your ${data.length} flips (${h} heads, ${data.length - h} tails).` : `Using your ${data.length} numbers (mean ${F(data.reduce((a, v) => a + v, 0) / data.length, 3)}).`)
            + (o.bad.length ? ` Skipped ${o.bad.length} entr${o.bad.length === 1 ? 'y' : 'ies'} that could not be read: ${o.bad.slice(0, 5).join(', ')}${o.bad.length > 5 ? ', …' : ''}.` : '')
            + (o.cut ? ` Only the first ${MAXN} were used (${o.cut} more were left out).` : '')
            + (o.outside ? ` ${o.outside} value${o.outside === 1 ? ' lies' : 's lie'} outside −5 to 5: ${o.outside === 1 ? 'it counts' : 'they count'} in the math but ${o.outside === 1 ? 'is' : 'are'} drawn at the edge of the plot.` : '');
        } }]);
      }
      function controls() {
        ownData();
        gP.innerHTML = ''; gD.innerHTML = ''; PG.el(gP, 'h3', 'pg-gh', 'Prior'); PG.el(gD, 'h3', 'pg-gh', 'Data');
        const sl = (g, key, o) => PG.ui.slider(g, Object.assign({ value: s[key], onInput: v => { s[key] = v; rebuildHist(); refresh(); } }, o));
        if (s.model === 'coin') {
          sl(gP, 'a', { label: 'Prior a (pseudo-heads)', min: 0.5, max: 30, step: 0.5, fmt: v => v.toFixed(1) });
          sl(gP, 'b', { label: 'Prior b (pseudo-tails)', min: 0.5, max: 30, step: 0.5, fmt: v => v.toFixed(1) });
          PG.ui.buttons(gD, [{ label: '+ Heads', primary: true, onClick: () => add(1) }, { label: '+ Tails', onClick: () => add(0) }, { label: 'Clear', onClick: () => { data = []; rebuildHist(); insp.pin(null); refresh(); } }]);
          sl(gD, 'p', { label: 'True chance of heads (stream)', min: 0, max: 1, step: 0.01, fmt: v => v.toFixed(2) });
        } else {
          sl(gP, 'mu0', { label: 'Prior mean μ₀', min: -3, max: 3, step: 0.1, fmt: v => v.toFixed(1) });
          sl(gP, 'tau0', { label: 'Prior sd τ₀', min: 0.1, max: 3, step: 0.05, fmt: v => v.toFixed(2) });
          sl(gD, 'sig', { label: 'Known noise sd σ', min: 0.2, max: 3, step: 0.05, fmt: v => v.toFixed(2) });
          sl(gD, 'mu', { label: 'True mean (stream)', min: -3.5, max: 3.5, step: 0.1, fmt: v => v.toFixed(1) });
          PG.ui.buttons(gD, [{ label: 'Clear', onClick: () => { data = []; rebuildHist(); insp.pin(null); refresh(); } }]);
          PG.ui.note(gD, 'Click the strip under the curves to add an observation there.');
        }
        sl(gD, 'level', { label: 'Credible interval', min: 0.5, max: 0.99, step: 0.01, fmt: v => Math.round(v * 100) + '%' });
      }
      controls();
      L.stage.className = 'pg-stage by-rows';
      const main = PG.canvas(L.stage, { label: 'Prior, likelihood and posterior curves', cls: 'by-main' });
      const tl = PG.canvas(L.stage, { label: 'The posterior after each observation', cls: 'by-small' });
      const STRIP = 44;
      const range = () => (s.model === 'coin' ? [0, 1] : [-5, 5]);
      // prior, likelihood (scaled) and posterior; in the Storyteller, the update made by observation t alone
      // (the posterior after t − 1 observations is the prior, the likelihood is that of observation t)
      function curves(n) {
        const [lo, hi] = range(), xs = Array.from({ length: n }, (_, i) => lo + (hi - lo) * i / (n - 1)), story = st.mx === 'story', t = X2.rev;
        const q = story ? hist[t] : hist[hist.length - 1], pq = story && t > 0 ? hist[t - 1] : null, ob = story ? data.slice(Math.max(0, t - 1), t) : null;
        if (s.model === 'coin') {
          const xx = xs.map(x => M.clamp(x, 1e-4, 1 - 1e-4)), hh = ob ? ob.reduce((a, v) => a + v, 0) : q.heads, tt = ob ? ob.length - hh : q.tails;
          return { xs, q, prior: xx.map(x => A.betaPdf(x, pq ? pq.a : s.a, pq ? pq.b : s.b)), lik: hh + tt ? xx.map(x => A.betaPdf(x, hh + 1, tt + 1)) : null, post: xx.map(x => A.betaPdf(x, q.a, q.b)), pred: null };
        }
        const nn = ob ? ob.length : q.n, xb = ob ? (nn ? ob[0] : null) : q.xbar;
        return { xs, q, prior: xs.map(x => A.normPdf(x, pq ? pq.mu : s.mu0, pq ? pq.tau : s.tau0)), lik: nn ? xs.map(x => A.normPdf(x, xb, s.sig / Math.sqrt(nn))) : null, post: xs.map(x => A.normPdf(x, q.mu, q.tau)), pred: xs.map(x => A.normPdf(x, q.pred.mean, q.pred.sd)) };
      }
      const pmean = q => (s.model === 'coin' ? q.mean : q.mu);
      const thStar = () => (X2.th != null ? X2.th : pmean(hist[hist.length - 1]));
      function draw() {
        const C = PG.col();
        if (main.visible()) {
          const { ctx, w, h } = main.fit(), cv = curves(301), q = cv.q, story = st.mx === 'story';
          ctx.fillStyle = C.surface; ctx.fillRect(0, 0, w, h);
          let ymax = 0; [cv.prior, cv.lik, cv.post].forEach(a => a && a.forEach(v => { if (isFinite(v)) ymax = Math.max(ymax, v); }));
          ymax = Math.min(ymax, s.model === 'coin' ? 40 : 10) * 1.12 || 1;
          const [lo, hi] = range(), v = PG.view({ x0: lo, x1: hi, y0: 0, y1: ymax }, w, h - STRIP, { pad: 10 }); main.v = v;
          ctx.strokeStyle = C.line; ctx.lineWidth = 1;
          const ticks = s.model === 'coin' ? [0, 0.25, 0.5, 0.75, 1] : [-4, -2, 0, 2, 4];
          ticks.forEach(t => { ctx.beginPath(); ctx.moveTo(v.X(t), 10); ctx.lineTo(v.X(t), v.Y(0)); ctx.stroke(); PG.text(ctx, String(t), v.X(t), v.Y(0) + 9, { C, size: 10, align: 'center', color: C.ink2 }); });
          ctx.beginPath(); ctx.moveTo(0, v.Y(0)); ctx.lineTo(w, v.Y(0)); ctx.strokeStyle = C.ink2; ctx.stroke();
          fillUnder(ctx, v, cv.xs, cv.post, PG.rgba(C.purple, 0.14));
          fillUnder(ctx, v, cv.xs, cv.post, PG.rgba(C.purple, 0.32), q.ci[0], q.ci[1]);
          curve(ctx, v, cv.xs, cv.prior, C.slate, 2, [6, 4]);
          if (cv.lik) curve(ctx, v, cv.xs, cv.lik, C.green, 2, [2, 3]);
          if (cv.pred) curve(ctx, v, cv.xs, cv.pred, C.orange, 1.6);
          curve(ctx, v, cv.xs, cv.post, C.purple, 2.8);
          const truth = s.model === 'coin' ? s.p : s.mu;
          vline(ctx, v, truth, C.gold, [5, 4], 1.4, 'true (stream)', 12);
          if (q.mle != null) vline(ctx, v, q.mle, C.green, null, 2, 'MLE', 34);
          if (q.map != null) vline(ctx, v, q.map, C.purple, null, 2, 'MAP', 56);
          const sel = mxOn() ? null : insp.active();
          if (sel && sel.kind === 'p') { const px = v.X(sel.x); ctx.strokeStyle = C.ink; ctx.lineWidth = 1.2; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(px, 10); ctx.lineTo(px, v.Y(0)); ctx.stroke(); ctx.setLineDash([]); }
          if (st.mx === 'detective') { const px = v.X(M.clamp(thStar(), lo, hi)); ctx.strokeStyle = C.ink; ctx.lineWidth = 1.4; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(px, 26); ctx.lineTo(px, v.Y(0)); ctx.stroke(); ctx.setLineDash([]); PG.text(ctx, (s.model === 'coin' ? 'θ*' : 'μ*') + ' (click to move)', px + 4, 22, { C, size: 10.5, bold: true, halo: true }); }
          if (story) PG.text(ctx, X2.rev ? `Observation ${X2.rev} of ${data.length}: the posterior after ${X2.rev - 1} is the prior` : 'Before any observation: the posterior is the prior', 10, 14, { C, size: 11.5, bold: true, halo: true });
          // legend
          const leg = [[C.slate, 'prior'], [C.green, 'likelihood (scaled)'], [C.purple, `posterior, ${Math.round(s.level * 100)}% interval shaded`]].concat(cv.pred ? [[C.orange, 'predictive for the next x']] : []);
          leg.forEach(([c, t], i) => PG.text(ctx, '— ' + t, w - 10, (story ? 30 : 14) + 15 * i, { C, size: 11, align: 'right', halo: true, bold: true, color: c }));
          // the observation strip (in the Storyteller: observation t ringed, later ones faint)
          const y0 = h - STRIP + 6; ctx.fillStyle = C.sunk; ctx.fillRect(0, y0, w, STRIP - 6);
          const ringed = i => (story ? i === X2.rev - 1 : !!(sel && sel.kind === 'step' && sel.id === i + 1)), later = i => story && i >= X2.rev;
          if (s.model === 'coin') {
            const off = story ? M.clamp(X2.rev - 30, 0, Math.max(0, data.length - 36)) : Math.max(0, data.length - 36), show = data.slice(off, off + 36), bw = Math.min(22, (w - 20) / 36);
            show.forEach((f, i) => { const cx = 12 + i * bw + bw / 2, cy = y0 + (STRIP - 6) / 2, idx = off + i; ctx.globalAlpha = later(idx) ? 0.3 : 1; ctx.beginPath(); ctx.arc(cx, cy, bw * 0.4, 0, 7); ctx.fillStyle = f ? C.teal : C.orange; ctx.fill(); if (ringed(idx)) { ctx.strokeStyle = C.ink; ctx.lineWidth = 2; ctx.stroke(); } PG.text(ctx, f ? 'H' : 'T', cx, cy + 0.5, { C, size: 10, bold: true, align: 'center', color: C.surface }); ctx.globalAlpha = 1; });
            if (!data.length) PG.text(ctx, 'Flips appear here: press + Heads, + Tails or Play stream', w / 2, y0 + (STRIP - 6) / 2, { C, size: 11.5, align: 'center', color: C.ink2 });
            main.strip = { y0, bw, off };
          } else {
            data.forEach((x, i) => { const px = v.X(M.clamp(x, lo, hi)), on = ringed(i); ctx.beginPath(); ctx.moveTo(px, y0 + 6); ctx.lineTo(px, h - 6); ctx.strokeStyle = on ? C.ink : PG.rgba(C.blue, later(i) ? 0.2 : 0.7); ctx.lineWidth = on ? 3 : 2; ctx.stroke(); });
            if (!data.length) PG.text(ctx, 'Click this strip to add an observation x, or press Play stream', w / 2, y0 + (STRIP - 6) / 2, { C, size: 11.5, align: 'center', color: C.ink2 });
            main.strip = { y0 };
          }
        }
        if (tl.visible()) {
          const { ctx, w, h } = tl.fit(), n = data.length, nmax = Math.max(10, n), [lo, hi] = range();
          ctx.fillStyle = C.surface; ctx.fillRect(0, 0, w, h);
          const v = PG.view({ x0: 0, x1: nmax, y0: lo, y1: hi }, w, h, { pad: 14 }); tl.v = v;
          ctx.beginPath(); hist.forEach((q, t) => ctx.lineTo(v.X(t), v.Y(q.ci[1]))); for (let t = hist.length - 1; t >= 0; t--) ctx.lineTo(v.X(t), v.Y(hist[t].ci[0])); ctx.closePath(); ctx.fillStyle = PG.rgba(C.purple, 0.22); ctx.fill();
          const truth = s.model === 'coin' ? s.p : s.mu;
          ctx.strokeStyle = C.gold; ctx.setLineDash([5, 4]); ctx.lineWidth = 1.4; ctx.beginPath(); ctx.moveTo(v.X(0), v.Y(truth)); ctx.lineTo(v.X(nmax), v.Y(truth)); ctx.stroke(); ctx.setLineDash([]);
          curve(ctx, v, hist.map((_, t) => t), hist.map(q => (s.model === 'coin' ? q.mean : q.mu)), C.purple, 2.4);
          curve(ctx, v, hist.map((_, t) => t), hist.map(q => (q.mle == null ? NaN : q.mle)), C.green, 1.5, [2, 3]);
          const sel = insp.active(); if (sel && sel.kind === 'step') { ctx.strokeStyle = C.ink; ctx.lineWidth = 1.4; ctx.beginPath(); ctx.moveTo(v.X(sel.id), 0); ctx.lineTo(v.X(sel.id), h); ctx.stroke(); }
          PG.text(ctx, `Posterior mean (purple) with its ${Math.round(s.level * 100)}% interval, MLE (green dots), true value (gold) after each observation · click a step`, 10, 11, { C, size: 10.5, bold: true, halo: true, color: C.ink2 });
          PG.text(ctx, `n = ${n}`, w - 10, h - 9, { C, size: 10.5, align: 'right', color: C.ink2 });
        }
      }
      function metrics() { const q = hist[hist.length - 1]; met.set(String(data.length), F(s.model === 'coin' ? q.mean : q.mu, 3), F(q.ci[1] - q.ci[0], 3)); }
      listen(main, {
        click: p => {
          const v = main.v; if (!v) return; const h = main.el.getBoundingClientRect().height;
          if (p.y > (main.strip ? main.strip.y0 : h - STRIP)) {
            if (s.model === 'normal') { add(+M.clamp(v.ix(p.x), -5, 5).toFixed(2)); return; }
            if (mxOn()) return;
            const i = Math.floor((p.x - 12) / main.strip.bw) + main.strip.off; if (i >= 0 && i < data.length) { insp.toggle({ kind: 'step', id: i + 1 }); draw(); }
            return;
          }
          const [lo, hi] = range();
          if (st.mx === 'detective') { X2.th = +M.clamp(v.ix(p.x), lo, hi).toFixed(3); draw(); renderMx(); insp.refresh(); return; }
          if (mxOn()) return;
          insp.toggle({ kind: 'p', id: 'p', x: M.clamp(v.ix(p.x), lo, hi) }); draw();
        },
        hover: p => { const v = main.v; if (!v) return; const h = main.el.getBoundingClientRect().height; if (p.y > h - STRIP) { main.el.style.cursor = s.model === 'normal' ? 'copy' : mxOn() ? 'default' : 'pointer'; return; } main.el.style.cursor = st.mx === 'detective' || !mxOn() ? 'crosshair' : 'default'; if (mxOn()) return; const [lo, hi] = range(); insp.hover({ kind: 'p', id: 'h' + Math.round(v.ix(p.x) * 400), x: M.clamp(v.ix(p.x), lo, hi) }); if (!insp.pinned) drawSoon(); },
        leave: () => { if (mxOn()) return; insp.hover(null); drawSoon(); }
      });
      listen(tl, { click: p => { const v = tl.v; if (!v) return; const t = Math.round(M.clamp(v.ix(p.x), 0, data.length)); insp.toggle({ kind: 'step', id: t }); draw(); },
        hover: p => { const v = tl.v; if (!v) return; insp.hover({ kind: 'step', id: Math.round(M.clamp(v.ix(p.x), 0, data.length)) }); if (!insp.pinned) drawSoon(); }, leave: () => { insp.hover(null); drawSoon(); } });
      if (RS && RS.data) data = RS.data.slice();   // back from another topic: the observations made before
      rebuildHist(); metrics();
      main.el.addEventListener('keydown', e => { if (s.model !== 'coin') return; if (e.key === 'h' || e.key === 'H') add(1); if (e.key === 't' || e.key === 'T') add(0); });
      function postTex(q) { return s.model === 'coin' ? `\\mathrm{Beta}(a+h,\\ b+t)=\\mathrm{Beta}(${T.n(s.a, 1)}+${q.heads},\\ ${T.n(s.b, 1)}+${q.tails})=\\mathrm{Beta}(${T.n(q.a, 1)},\\ ${T.n(q.b, 1)})` : `\\frac{1}{\\tau_n^2}=\\frac{1}{\\tau_0^2}+\\frac{n}{\\sigma^2}=${T.n(1 / s.tau0 ** 2, 3)}+\\frac{${q.n}}{${T.n(s.sig ** 2, 3)}}=${T.n(q.prec, 3)},\\quad \\mu_n=\\tau_n^2\\Big(\\frac{\\mu_0}{\\tau_0^2}+\\frac{\\sum x_i}{\\sigma^2}\\Big)=${T.n(q.mu, 3)}`; }
      function rowsOf(q) {
        const lv = Math.round(s.level * 100) + '% interval';
        return s.model === 'coin' ? [['heads · tails', `${q.heads} · ${q.tails}`], ['posterior mean a′/(a′+b′)', F(q.mean, 4)], ['MAP (a′−1)/(a′+b′−2)', q.map == null ? 'none (a′ or b′ ≤ 1)' : F(q.map, 4)], ['MLE h/n', q.mle == null ? 'none (no data)' : F(q.mle, 4)], [lv, `[${F(q.ci[0], 3)}, ${F(q.ci[1], 3)}]`], ['P(next flip is heads)', F(q.predHeads, 4)]]
          : [['n · sample mean x̄', `${q.n} · ${q.xbar == null ? '–' : F(q.xbar, 3)}`], ['posterior mean μₙ (= MAP)', F(q.mu, 4)], ['posterior sd τₙ', F(q.tau, 4)], ['MLE x̄', q.mle == null ? 'none (no data)' : F(q.mle, 4)], [lv, `[${F(q.ci[0], 3)}, ${F(q.ci[1], 3)}]`], ['weight on the prior mean', F(q.weightPrior, 3)], ['next x ~ N(μₙ, τₙ² + σ²)', `sd ${F(q.pred.sd, 3)}`]];
      }
      /* ---------- explain modes: Bayes' rule as a block diagram, the counts and the evidence that add up ---------- */
      const coin = () => s.model === 'coin', TH = () => (coin() ? 'θ' : 'μ');
      const basePr = () => (coin() ? { a: s.a, b: s.b } : { mu: s.mu0, tau: s.tau0 });
      const asPr = q => (coin() ? { a: q.a, b: q.b } : { mu: q.mu, tau: q.tau });
      const bayOf = (pr, obs, th) => (coin() ? A.coinBayes(pr.a, pr.b, obs, th) : A.normalBayes(pr.mu, pr.tau, s.sig, obs, th));
      const postOf = (pr, obs) => (coin() ? A.coinPosterior(pr.a, pr.b, obs, s.level) : A.normalPosterior(pr.mu, pr.tau, s.sig, obs, s.level));
      const ghid = () => st.mx === 'guess' && st.guess == null;
      // the update the panel shows: Detective, all the data from the prior; Storyteller, observation t alone, with the
      // posterior after t − 1 as the prior; Guess first, the new batch, with the current posterior as the prior
      function trans() {
        let pr, obs, i0 = 0;
        if (st.mx === 'story') { const t = X2.rev; pr = t ? asPr(hist[t - 1]) : basePr(); obs = data.slice(Math.max(0, t - 1), t); i0 = Math.max(0, t - 1); }
        else if (st.mx === 'guess') {
          if (X2.res) { pr = asPr(hist[X2.res.n0]); obs = X2.res.batch; i0 = X2.res.n0; }
          else { pr = asPr(hist[hist.length - 1]); obs = X2.batch ? X2.batch.v : []; i0 = data.length; }
        } else { pr = basePr(); obs = data; }
        const b0 = bayOf(pr, obs), th = st.mx === 'detective' && X2.th != null ? X2.th : b0.mean;
        return { pr, obs, i0, b: bayOf(pr, obs, th), q: postOf(pr, obs) };
      }
      const prName = pr => (coin() ? `Beta(${F(pr.a, 1)}, ${F(pr.b, 1)})` : `N(${F(pr.mu, 2)}, ${F(pr.tau, 2)}²)`);
      const poName = b => (coin() ? `Beta(${F(b.a2, 1)}, ${F(b.b2, 1)})` : `N(${F(b.mu, 2)}, ${F(b.tau, 2)}²)`);
      const obsText = (obs, k) => (coin() ? (obs.length > k ? '…' : '') + obs.slice(-k).map(f => (f ? 'H' : 'T')).join('') : (obs.length > k ? '…, ' : '') + obs.slice(-k).map(x => F(x, 1)).join(', '));
      function upDiagram(T, dim) {
        const D = PG.dg({ sel: selBox(), dim }), b = T.b, q = T.q, w = 140, X = [8, 172, 336, 500], y = 30, hh = 52, y2 = 116, h2 = 44, th = TH();
        let h = ['prior', 'likelihood', 'evidence', 'posterior'].map((t, i) => D.lab(X[i] + w / 2, 18, t, 'h')).join('');
        h += D.node('prior', X[0], y, w, hh, 'slate', prName(T.pr), `at ${th}*: ${fv(b.lpr)}`)
          + D.lab(160, y + 32, '×') + D.node('lik', X[1], y, w, hh, 'green', coin() ? `${b.h} head${b.h === 1 ? '' : 's'}, ${b.t} tail${b.t === 1 ? '' : 's'}` : `${b.n} value${b.n === 1 ? '' : 's'}${b.n ? `, x̄ ${F(b.xbar, 2)}` : ''}`, `at ${th}*: ${fv(b.llk)}`)
          + D.lab(324, y + 32, '÷') + D.node('ev', X[2], y, w, hh, 'gold', 'p(D), any ' + th, fv(b.lev))
          + D.lab(488, y + 32, '=') + D.node('post', X[3], y, w, hh, 'purple', poName(b), `at ${th}*: ${fv(b.lpo)}`);
        h += D.edge(X[0] + w / 2, y2, X[0] + w / 2, y + hh, true) + D.edge(X[1] + w / 2, y2, X[1] + w / 2, y + hh, true) + D.edge(X[3] + w / 2, y + hh, X[3] + w / 2, y2, true) + D.edge(X[3] + 24, y + hh, X[2] + w / 2, y2);
        const pm = coin() ? q.mean : q.mu;
        h += D.node('th', X[0], y2, w, h2, 'slate', `${th}* = ${F(b.th, 3)}`, st.mx === 'detective' ? 'click plot to move' : 'the posterior mean')
          + D.node('data', X[1], y2, w, h2, 'blue', T.obs.length ? obsText(T.obs, coin() ? 12 : 3) : 'no data yet', T.obs.length ? (coin() ? `MLE ${F(b.h / b.n, 3)}` : `n = ${b.n}`) : '')
          + D.node('est', X[2], y2, w, h2, 'purple', `mean ${F(pm, 3)}`, `${Math.round(s.level * 100)}% [${F(q.ci[0], 2)}, ${F(q.ci[1], 2)}]`)
          + D.node('pred', X[3], y2, w, h2, 'orange', coin() ? 'next flip' : 'next x', coin() ? `P(heads) = ${F(q.predHeads, 3)}` : `N(${F(q.pred.mean, 2)}, ${F(q.pred.sd, 2)}²)`);
        h += D.lab(8, 184, `At ${th}* = ${F(b.th, 3)}: ${fv(b.lpr)} × ${fv(b.llk)} ÷ ${fv(b.lev)} = ${fv(b.lpo)}   (prior × likelihood ÷ evidence = posterior)`, 's', 'start');
        return D.svg(194, h, 'Bayes\' rule as a block diagram with the numbers of this update');
      }
      function upStack(T) {
        const b = T.b;
        if (coin()) return stackSvg([
          { label: 'a′ = a + heads', parts: [[T.pr.a, 'slate', `a ${F(T.pr.a, 1)}`, 'pa'], [b.h, 'teal', `+${b.h}`, 'ph']], total: `= ${F(b.a2, 1)}` },
          { label: 'b′ = b + tails', parts: [[T.pr.b, 'slate', `b ${F(T.pr.b, 1)}`, 'pb'], [b.t, 'orange', `+${b.t}`, 'pt']], total: `= ${F(b.b2, 1)}` }], 'The counts add up: prior pseudo-counts + data');
        return stackSvg([
          { label: 'precision 1/τ²', parts: [[b.parts.prec[0], 'slate', 'prior', 'pp'], [b.parts.prec[1], 'blue', 'data', 'pd']], total: `= ${F(1 / b.tau ** 2, 2)}, τₙ = ${F(b.tau, 3)}` },
          { label: 'weights on μ₀, x̄', own: true, parts: [[b.parts.w[0], 'slate', 'μ₀', 'pw0'], [b.parts.w[1], 'blue', 'x̄', 'pw1']], total: `μₙ = ${F(b.mu, 3)}` }], 'The precisions add up; the mean is a weighted average');
      }
      function upCols(T) {
        const b = T.b, n = b.seq.length, K = 14, terms = [];
        const col = (v, i) => [v, String(T.i0 + i + 1), coin() ? (T.obs[i] ? 'teal' : 'orange') : 'blue', 'evc'];
        if (n > K + 1) { terms.push([b.seq.slice(0, n - K).reduce((a, v) => a + v, 0), `1–${n - K}`, 'slate', 'evc']); for (let i = n - K; i < n; i++) terms.push(col(b.seq[i], i)); }
        else b.seq.forEach((v, i) => terms.push(col(v, i)));
        return colSvg(terms, [b.lev, 'log p(D)', 'gold', 'ev'], 'The evidence adds up, one observation at a time', n ? `log p(D) = Σ log p(xₜ | earlier observations): the ${n} logs add up to ${F(b.lev, 3)}` : 'No observations yet: p(D) = 1, log p(D) = 0');
      }
      function newBatch() { const k = [3, 5, 8, 12, 20][Math.floor(r() * 5)]; return { model: s.model, v: Array.from({ length: k }, draw1) }; }
      function upPanel() {
        const n = data.length, nm = coin() ? 'Beta–Binomial' : 'Normal–Normal';
        if (st.mx === 'detective') { const T = trans(); return head(`Bayes' rule · <b>${nm}</b>`, 'click any box') + upDiagram(T) + upStack(T) + upCols(T); }
        if (st.mx === 'story') {
          const T = trans(), t = X2.rev, b = T.b, pq = t ? hist[t - 1] : null, q = hist[t];
          const cap = !n ? 'Add observations first (+ Heads, + Tails, Play stream or Your data), then replay them.'
            : !t ? `Step 0: before any observation the posterior is the prior, ${prName(basePr())}. Press Step › for observation 1.`
              : coin() ? `Flip ${t} was <b>${data[t - 1] ? 'heads' : 'tails'}</b>: ${prName(asPr(pq))} → ${poName(b)}. Its evidence is the chance the old posterior gave it, ${F(Math.exp(b.lev), 3)}. The mean moved from ${F(pq.mean, 3)} to ${F(q.mean, 3)}.`
                : `Observation ${t} was x = ${F(data[t - 1], 2)}: the mean moved from ${F(pq.mu, 3)} to ${F(q.mu, 3)} and the sd shrank from ${F(pq.tau, 3)} to ${F(q.tau, 3)}.`;
          return bar2(n && t >= n, `observation ${t} of ${n}`) + `<p class="by-cap">${cap}</p>` + head(`One update · <b>${nm}</b>`, 'yesterday\'s posterior is today\'s prior') + upDiagram(T) + upStack(T);
        }
        // Guess first: a batch of new observations, kept out of the data until the guess
        if (n >= MAXN) return `<p class="by-cap">The data are full (${MAXN} observations). Press Clear in the rail to play again.</p>`;
        if (!X2.res && !X2.batch) X2.batch = newBatch();
        const sc = scoreOf(); let T = trans(), b = T.b;
        const answer = ok => verdict(ok, X2.res ? `${ok ? 'Right' : 'Not this time'}: the posterior mean went from ${F(X2.res.m0, 3)} to <b>${F(X2.res.m1, 3)}</b>; you picked ${F(X2.res.pick, 3)}. Score ${sc[0]} of ${sc[1]}. <button type="button" class="btn primary" data-act="next">Next batch</button>` : 'Not this time: the posterior mean went from 0.000 to 0.000; you picked 0.000. Score 0 of 0. <button type="button" class="btn">Next batch</button>')
          + head('The update', 'click any box') + upDiagram(T) + upStack(T);
        if (X2.res) return answer(X2.res.ok);
        const m0 = pmean(hist[n]), optsOf = bb => { const mle = coin() ? bb.h / bb.n : bb.xbar; return A.guessOptions(bb.mean, [m0, mle, (m0 + mle) / 2], coin() ? 0.02 : 0.05); };
        X2.opts = optsOf(b);
        // a batch that agrees with the current belief makes the choices too close to tell apart: draw another
        for (let tries = 0; tries < 8 && X2.opts.length < 3; tries++) { X2.batch = newBatch(); T = trans(); b = T.b; X2.opts = optsOf(b); }
        const k = b.n;
        const what = coin() ? `${k} new flips from the stream: <span class="by-mono">${obsText(X2.batch.v, 20)}</span> (${b.h} heads, ${b.t} tails).` : `${k} new values from the stream, mean ${F(b.xbar, 2)}: <span class="by-mono">${obsText(X2.batch.v, 8)}</span>.`;
        const card = PG.guessCard({ question: `Guess first: where will the posterior mean be?`, options: X2.opts.map((o, i) => [String(i), F(o.v, 3), 'blue']), score: sc })
          .replace('</p>', `</p><p class="by-gx">The posterior mean is now <b>${F(m0, 3)}</b>. Then come ${what}</p>`);
        return guessWrap(answer(false), card);
      }
      // an Inspector card for each box (the math with this update's numbers)
      function upCard(id) {
        if (ghid()) return null;
        const C = PG.col(), R = trans(), b = R.b, q = R.q, th = TH(), c = coin(), pr = R.pr, at =`${th}^*=${T.n(b.th, 3)}`;
        const scope = st.mx === 'story' ? (X2.rev ? `Observation ${X2.rev}` : 'Step 0') : st.mx === 'guess' ? 'The new batch' : 'All the data';
        const ident = `\\underbrace{${T.n(b.lpr, 3)}}_{\\log\\text{prior}}+\\underbrace{${T.n(b.llk, 3)}}_{\\log\\text{likelihood}}-\\underbrace{(${T.n(b.lev, 3)})}_{\\log p(D)}=\\underbrace{${T.n(b.lpo, 3)}}_{\\log\\text{posterior}}`;
        const K = { kicker: scope };
        if (id === 'prior') return Object.assign(K, { title: 'Prior ' + prName(pr), color: C.slate, body: `<p>${st.mx === 'story' && X2.rev ? `The belief before observation ${X2.rev}: the posterior after the first ${X2.rev - 1}. Updating one observation at a time gives the same answer as all at once.` : st.mx === 'guess' ? 'The belief before the new batch: the posterior after the data so far.' : 'The belief before any data.'} The diagram evaluates every density at the same point ${th}* so the four numbers can be checked against each other.</p>`,
          tex: c ? `p(\\theta)=\\frac{\\theta^{a-1}(1-\\theta)^{b-1}}{B(a,b)},\\quad p(${at})=${tv(b.lpr)}` : `p(\\mu)=\\mathcal N(\\mu;\\ ${T.n(pr.mu, 3)},\\ ${T.n(pr.tau, 3)}^2),\\quad p(${at})=${tv(b.lpr)}`, rows: c ? [['a · b', `${F(pr.a, 2)} · ${F(pr.b, 2)}`], ['prior mean a/(a+b)', F(pr.a / (pr.a + pr.b), 4)]] : [['μ₀ · τ₀', `${F(pr.mu, 3)} · ${F(pr.tau, 3)}`]] });
        if (id === 'lik' || id === 'data') return Object.assign(K, { title: c ? `${b.h} heads, ${b.t} tails` : `${b.n} observation${b.n === 1 ? '' : 's'}`, color: id === 'lik' ? C.green : C.blue,
          body: `<p>The likelihood is the probability of exactly these observations if ${th} were the true value. As a function of ${th} it is not a distribution (it need not integrate to 1); the green curve shows its shape, scaled.</p>`,
          tex: c ? `p(D\\mid\\theta)=\\theta^{h}(1-\\theta)^{t}=${T.n(b.th, 3)}^{${b.h}}\\,(1-${T.n(b.th, 3)})^{${b.t}}=${tv(b.llk)}` : `p(x\\mid\\mu)=\\prod_{i=1}^{${b.n}}\\mathcal N(x_i;\\ \\mu,\\ ${T.n(s.sig, 2)}^2),\\quad \\log p(x\\mid ${at})=${T.n(b.llk, 3)}`,
          rows: c ? [['heads h · tails t', `${b.h} · ${b.t}`], ['maximum-likelihood estimate (MLE) h/n', b.n ? F(b.h / b.n, 4) : 'none (no data)']] : [['n · sample mean x̄', `${b.n} · ${b.n ? F(b.xbar, 3) : '–'}`], ['known noise sd σ', F(s.sig, 3)]] });
        if (id === 'ev' || id === 'evc') {
          const last = b.seq.slice(-4).map((v, i) => [`log p(x${b.seq.length - Math.min(4, b.seq.length) + i + 1 + R.i0} | earlier)`, F(v, 4)]);
          return Object.assign(K, { title: `log p(D) = ${F(b.lev, 4)}`, color: C.gold,
            body: `<p>The evidence p(D) is the probability of the data averaged over the prior. It is the same for every ${th}: it only rescales prior × likelihood so the posterior integrates to 1. By the chain rule it is a product of predictive probabilities, one per observation, so its log is a sum: the columns in the panel.</p>`,
            tex: [c ? `p(D)=\\int_0^1\\theta^{h}(1-\\theta)^{t}\\,p(\\theta)\\,d\\theta=\\frac{B(a+h,\\,b+t)}{B(a,\\,b)}=${tv(b.lev)}` : `p(x)=\\mathcal N\\big(x;\\ \\mu_0\\mathbf 1,\\ \\sigma^2I+\\tau_0^2\\mathbf 1\\mathbf 1^\\top\\big)=${tv(b.lev)}`,
              `\\log p(D)=\\sum_{t}\\log p(x_t\\mid x_1,\\dots,x_{t-1})=${T.n(b.lev, 4)}`].concat(c ? ['p(x_t=\\text{heads}\\mid\\text{earlier})=\\frac{a_{t-1}}{a_{t-1}+b_{t-1}}'] : ['p(x_t\\mid\\text{earlier})=\\mathcal N(x_t;\\ \\mu_{t-1},\\ \\tau_{t-1}^2+\\sigma^2)']),
            rows: last.concat(b.seq.length > 4 ? [['…', `${b.seq.length - 4} earlier terms`]] : []) });
        }
        if (id === 'post' || id === 'th') return Object.assign(K, { title: 'Posterior ' + poName(b), color: C.purple,
          body: `<p>Bayes' rule at ${th}* = ${F(b.th, 3)}, in logs: the four boxes of the top row. ${id === 'th' ? (st.mx === 'detective' ? 'Click the plot to move ' + th + '*; the evidence stays the same, the other three change.' : th + '* is the posterior mean here.') : (c ? 'The Beta prior is conjugate to the coin: the posterior is again a Beta, with the counts added.' : 'The Normal prior is conjugate to Normal noise: the posterior is again Normal.')}</p>`,
          tex: [`\\log p(${at}\\mid D)=\\log p(${at})+\\log p(D\\mid ${at})-\\log p(D)`, ident], rows: rowsOf(q) });
        if (id === 'est') return Object.assign(K, { title: `Posterior mean ${F(c ? q.mean : q.mu, 4)}`, color: C.purple, body: `<p>Summaries of the posterior: its mean, its peak (MAP, maximum a posteriori) and an equal-tailed credible interval holding ${Math.round(s.level * 100)}% of its probability.</p>`, tex: postTexOf(pr, q), rows: rowsOf(q) });
        if (id === 'pred') return Object.assign(K, { title: c ? `P(next flip is heads) = ${F(q.predHeads, 4)}` : `next x ~ N(${F(q.pred.mean, 3)}, ${F(q.pred.sd, 3)}²)`, color: C.orange,
          body: c ? '<p>The posterior predictive averages the chance of heads over the posterior: it equals the posterior mean. This is also the evidence the next flip would contribute if it came up heads.</p>' : '<p>The posterior predictive adds the noise back: its variance is the posterior variance plus σ², so it never gets narrower than σ.</p>',
          tex: c ? `P(\\text{heads})=\\int_0^1\\theta\\,p(\\theta\\mid D)\\,d\\theta=\\frac{a'}{a'+b'}=\\frac{${T.n(b.a2, 1)}}{${T.n(b.a2 + b.b2, 1)}}=${T.n(q.predHeads, 4)}` : `\\sigma^2_{\\text{pred}}=\\tau_n^2+\\sigma^2=${T.n(q.tau ** 2, 4)}+${T.n(s.sig ** 2, 4)}=${T.n(q.pred.sd ** 2, 4)}` });
        if (c && ['pa', 'ph', 'pb', 'pt'].includes(id)) return Object.assign(K, { title: `a′ = ${F(b.a2, 1)}, b′ = ${F(b.b2, 1)}`, color: C.teal,
          body: '<p>Multiplying the Beta prior θ^(a−1)(1−θ)^(b−1) by the likelihood θ^h(1−θ)^t just adds exponents: the prior acts like a pseudo-heads and b pseudo-tails seen before the data. A strong prior is one with large a + b.</p>',
          tex: [`a'=a+h=${T.n(pr.a, 1)}+${b.h}=${T.n(b.a2, 1)}`, `b'=b+t=${T.n(pr.b, 1)}+${b.t}=${T.n(b.b2, 1)}`], rows: [['prior weight a + b', F(pr.a + pr.b, 1)], ['data weight n', String(b.n)], ['share of the data', F(b.n / (pr.a + pr.b + b.n), 3)]] });
        if (!c && ['pp', 'pd', 'pw0', 'pw1'].includes(id)) return Object.assign(K, { title: `μₙ = ${F(b.mu, 4)}, τₙ = ${F(b.tau, 4)}`, color: C.blue,
          body: '<p>Precision is 1 / variance. The prior and each observation add their precisions; the posterior mean weights the prior mean and the sample mean by their shares of the precision. More data, or less noise, moves the weight to x̄.</p>',
          tex: [`\\frac1{\\tau_n^2}=\\frac1{\\tau_0^2}+\\frac{n}{\\sigma^2}=${T.n(b.parts.prec[0], 3)}+${T.n(b.parts.prec[1], 3)}=${T.n(1 / b.tau ** 2, 3)}`, `\\mu_n=w_0\\mu_0+(1-w_0)\\bar x=${T.n(b.w0, 3)}\\cdot(${T.n(pr.mu, 3)})+${T.n(1 - b.w0, 3)}\\cdot(${b.n ? T.n(b.xbar, 3) : '0'})=${T.n(b.mu, 4)}`],
          rows: [['weight on the prior mean w₀', F(b.w0, 4)], ['weight on x̄', F(1 - b.w0, 4)]] });
        return null;
      }
      function postTexOf(pr, q) { return s.model === 'coin' ? `\\mathrm{Beta}(a+h,\\ b+t)=\\mathrm{Beta}(${T.n(pr.a, 1)}+${q.heads},\\ ${T.n(pr.b, 1)}+${q.tails})=\\mathrm{Beta}(${T.n(q.a, 1)},\\ ${T.n(q.b, 1)})` : `\\frac{1}{\\tau_n^2}=\\frac{1}{\\tau_0^2}+\\frac{n}{\\sigma^2}=${T.n(1 / pr.tau ** 2, 3)}+\\frac{${q.n}}{${T.n(s.sig ** 2, 3)}}=${T.n(q.prec, 3)},\\quad \\mu_n=${T.n(q.mu, 3)}`; }
      function upAct(a) {
        if (a === 'next') { X2.res = null; st.guess = null; X2.batch = newBatch(); renderMx(); insp.refresh(); return; }
        const show = quick => { if (!quick) { draw(); renderMx(); insp.refresh(); } };
        if (a === 'play') {
          if (storyT) { stopStory(); renderMx(); return; }
          runner.stop(); if (X2.rev >= data.length) X2.rev = 0;
          playStory(quick => { if (X2.rev >= data.length) return false; X2.rev++; show(quick); return X2.rev < data.length; }); return;
        }
        stopStory();
        if (a === 'reset') X2.rev = 0;
        if (a === 'fwd') X2.rev = Math.min(data.length, X2.rev + 1);
        if (a === 'back') X2.rev = Math.max(0, X2.rev - 1);
        show();
      }
      function upGuess(i) {
        const o = X2.opts && X2.opts[+i]; if (!o || X2.res || !X2.batch || st.mx !== 'guess') return;
        const n0 = data.length, m0 = pmean(hist[n0]), sc = scoreOf(); sc[1]++; if (o.right) sc[0]++;
        for (const v of X2.batch.v) { if (data.length >= MAXN) break; data.push(v); hist.push(post()); }
        st.guess = o.v; X2.res = { n0, batch: data.slice(n0), m0, m1: pmean(hist[data.length]), pick: o.v, ok: o.right }; X2.batch = null;
        refresh();
      }
      function upIdle() {
        if (ghid()) return { kicker: 'Guess first', title: 'Make your guess', body: '<p>The Inspector opens after you guess. Read the new observations in the panel, then pick where the posterior mean will land.</p>' };
        const c = upCard('post'); c.foot = 'Click any box or bar in the panel to see its math.'; return c;
      }
      return {
        draw, params: () => (s.model === 'coin' ? { um: 'coin', a: s.a, b: s.b, p: s.p, lv: s.level } : { um: 'normal', mu0: s.mu0, tau0: s.tau0, nsd: s.sig, mu: s.mu, lv: s.level }),
        destroy() { runner.stop(); }, snap: () => ({ data: data.slice() }),
        panel: upPanel, card: upCard, act: upAct, guess: upGuess, mxIdle: upIdle,
        box(id) { if (ghid()) return; stopStory(); insp.toggle({ kind: 'box', id }); renderMx(); },
        onMx() { runner.el.parentNode.hidden = st.mx === 'guess'; if (st.mx === 'guess') runner.stop(); X2.rev = data.length; X2.res = null; X2.opts = null; draw(); },
        idle() {
          const q = hist[hist.length - 1];
          if (s.model === 'coin') return { kicker: 'Beta–Binomial updating', title: 'Belief about a coin\'s chance of heads', color: PG.col().purple,
            body: '<p>The prior Beta(a, b) acts like a pseudo-heads and b pseudo-tails seen before any data. Each flip multiplies the prior by the likelihood p (heads) or 1 − p (tails); the result is again a Beta distribution, so updating just adds counts. This is a conjugate prior.</p><p>MLE is the maximum-likelihood estimate (the share of heads), MAP the maximum a posteriori estimate (the peak of the posterior). Hover the curves for the numbers at any p; click a flip or a step for the update it caused.</p>',
            tex: ['p(\\theta\\mid D)=\\frac{p(D\\mid\\theta)\\,p(\\theta)}{p(D)}\\ \\propto\\ \\theta^{h}(1-\\theta)^{t}\\cdot\\theta^{a-1}(1-\\theta)^{b-1}', postTex(q)], rows: rowsOf(q),
            mini: (ctx, w, h) => { const C = PG.col(), m = 10, pm = Array.from({ length: m + 1 }, (_, k) => A.betaBinomPmf(k, m, q.a, q.b)), mx = Math.max(...pm), bw = (w - 20) / (m + 1); pm.forEach((v, k) => { const hh = (h - 30) * v / mx; ctx.fillStyle = PG.rgba(C.teal, 0.8); ctx.fillRect(10 + k * bw + 2, h - 14 - hh, bw - 4, hh); PG.text(ctx, String(k), 10 + k * bw + bw / 2, h - 6, { C, size: 9.5, align: 'center', color: C.ink2 }); }); PG.text(ctx, 'posterior predictive: heads in the next 10 flips', 8, 9, { C, size: 10, color: C.ink2 }); } };
          return { kicker: 'Normal–Normal updating', title: 'Belief about a mean, with known noise', color: PG.col().purple,
            body: '<p>The unknown mean μ has a Normal prior N(μ₀, τ₀²); each observation x is μ plus Normal noise with known sd σ. The posterior is Normal again. Precisions (1 / variance) add, and the posterior mean is a precision-weighted average of the prior mean and the data, so the prior\'s weight fades as n grows.</p><p>MLE is the maximum-likelihood estimate (the sample mean); MAP, the maximum a posteriori estimate, equals the posterior mean here. The orange curve is the posterior predictive for the next observation: wider than the posterior, because it adds the noise σ² back.</p>',
            tex: ['p(\\mu\\mid x_{1..n})\\propto \\mathcal N(\\mu;\\mu_0,\\tau_0^2)\\prod_i \\mathcal N(x_i;\\mu,\\sigma^2)', postTex(q)], rows: rowsOf(q) };
        },
        explain(sel) {
          const C = PG.col();
          if (sel.kind === 'step') {
            const t = M.clamp(sel.id, 0, data.length), q = hist[t], pr = t > 0 ? hist[t - 1] : null, obs = t > 0 ? data[t - 1] : null;
            const what = t === 0 ? 'Before any data: the posterior is the prior.' : s.model === 'coin' ? `Flip ${t} was <b>${obs ? 'heads' : 'tails'}</b>, so ${obs ? 'a' : 'b'} goes up by one: Beta(${F(pr.a, 1)}, ${F(pr.b, 1)}) → Beta(${F(q.a, 1)}, ${F(q.b, 1)}). The mean moved from ${F(pr.mean, 3)} to ${F(q.mean, 3)}.` : `Observation ${t} was x = ${F(obs, 2)}. The precision grew from ${F(pr.prec, 3)} to ${F(q.prec, 3)} and the mean moved from ${F(pr.mu, 3)} to ${F(q.mu, 3)}.`;
            return { kicker: `After ${t} observation${t === 1 ? '' : 's'}`, title: s.model === 'coin' ? `Beta(${F(q.a, 1)}, ${F(q.b, 1)})` : `N(${F(q.mu, 3)}, ${F(q.tau, 3)}²)`, color: C.purple, body: `<p>${what}</p>`, tex: postTex(q), rows: rowsOf(q) };
          }
          if (sel.kind === 'p') {
            const q = hist[hist.length - 1], th = sel.x;
            if (s.model === 'coin') {
              const tc = M.clamp(th, 1e-6, 1 - 1e-6), lpr = A.betaLogPdf(tc, s.a, s.b), llk = q.heads * Math.log(tc) + q.tails * Math.log1p(-tc), lpo = A.betaLogPdf(tc, q.a, q.b), lev = A.betaln(q.a, q.b) - A.betaln(s.a, s.b);
              return { kicker: `At θ = ${F(th, 3)}`, title: `posterior density ${F(Math.exp(lpo), 3)}`, color: C.purple,
                body: `<p>Bayes' rule, in logs, at this θ: the log posterior is the log prior plus the log likelihood minus the log evidence p(D). The evidence does not depend on θ: hover elsewhere and the last line stays the same.</p>`,
                tex: [`\\log p(\\theta\\mid D)=\\underbrace{${T.n(lpr, 3)}}_{\\log\\text{prior}}+\\underbrace{${T.n(llk, 3)}}_{h\\log\\theta+t\\log(1-\\theta)}-\\underbrace{(${T.n(lev, 3)})}_{\\log p(D)}=${T.n(lpo, 3)}`, `\\log p(D)=\\log\\frac{B(a+h,\\,b+t)}{B(a,\\,b)}=${T.n(lev, 4)}`],
                rows: [['prior density', F(Math.exp(lpr), 4)], ['likelihood θʰ(1−θ)ᵗ', F(Math.exp(llk), 4)], ['posterior density', F(Math.exp(lpo), 4)], ['P(θ ≤ ' + F(th, 2) + ' | data)', F(A.betainc(q.a, q.b, tc), 4)]] };
            }
            const lpr = Math.log(A.normPdf(th, s.mu0, s.tau0)), llk = data.reduce((a, x) => a + Math.log(A.normPdf(x, th, s.sig)), 0), lpo = Math.log(A.normPdf(th, q.mu, q.tau));
            return { kicker: `At μ = ${F(th, 3)}`, title: `posterior density ${F(Math.exp(lpo), 3)}`, color: C.purple,
              body: `<p>The log posterior at this μ is the log prior plus the log likelihood of all ${data.length} observations, minus the log evidence log p(x), which is the same number for every μ.</p>`,
              tex: [`\\log p(\\mu\\mid x)=\\underbrace{${T.n(lpr, 3)}}_{\\log\\text{prior}}+\\underbrace{${T.n(llk, 3)}}_{\\sum\\log\\mathcal N(x_i;\\mu,\\sigma^2)}-\\underbrace{(${T.n(lpr + llk - lpo, 3)})}_{\\log p(x)}=${T.n(lpo, 3)}`],
              rows: [['prior density', F(Math.exp(lpr), 4)], ['log likelihood', F(llk, 4)], ['posterior density', F(Math.exp(lpo), 4)], ['P(μ ≤ ' + F(th, 2) + ' | data)', F(A.normCdf((th - q.mu) / q.tau), 4)]] };
          }
          return null;
        }
      };
    }

    /* ================= (b) Gaussian process regression ================= */
    function mountGP() {
      const s = { preset: A.GP_PRESETS[Q.gd] ? Q.gd : 'sine', kind: A.KERNELS[Q.k] ? Q.k : 'rbf', ns: num(Q.ns, 3), heat: Q.heat === 'prior' ? 'prior' : 'post', click: 'inspect', zseed: 1,
        th: { amp: num(Q.amp, 1), ell: num(Q.ell, 0.3), period: num(Q.per, 0.5), slope: num(Q.slope, 0.8), bias: num(Q.bias, 0.5), noise: num(Q.noise, 0.1) } };
      const BOX = { x0: -1.1, x1: 1.1, y0: -3, y1: 3 }, GRID = Array.from({ length: 101 }, (_, i) => -1.1 + 2.2 * i / 100), HG = Array.from({ length: 44 }, (_, i) => -1.1 + 2.2 * i / 43);
      let X = [], Y = [], model = null, err = '', post = null, samples = [], Z = [], heatS = null, land = null, trail = [], fitting = 0, ver = 0, dragI = -1, landT = 0;
      const ctl = {};
      const g1 = PG.ui.group(railBox, 'Data');
      PG.ui.select(g1, { label: 'Observations', value: s.preset, options: Object.entries(A.GP_PRESETS), onChange: v => { s.preset = v; load(); } });
      PG.ui.seg(g1, { label: 'Clicking the plot', value: 'inspect', options: [['inspect', 'Inspect', 'Click to explain; drag a point to move it'], ['add', '+ Add'], ['erase', 'Erase']], onChange: v => { s.click = v; } });
      const g2 = PG.ui.group(railBox, 'Kernel');
      PG.ui.select(g2, { label: 'Kernel k(x, x′)', value: s.kind, options: Object.entries(A.KERNELS), onChange: v => { s.kind = v; stopFit(); trail = []; params(); refit(true); } });
      const gp = PG.el(g2, 'div', 'by-rail');
      const fitB = PG.ui.buttons(g2, [{ label: 'Fit by marginal likelihood', primary: true, onClick: () => startFit() }]).btns[0];
      const g3 = PG.ui.group(railBox, 'Show');
      PG.ui.slider(g3, { label: 'Sampled functions', min: 0, max: 5, value: s.ns, onInput: v => { s.ns = v; sample(); save(); draw(); } });
      PG.ui.buttons(g3, [{ label: 'New samples', onClick: () => { s.zseed++; makeZ(); sample(); draw(); } }]);
      PG.ui.seg(g3, { label: 'Heat map', value: s.heat, options: [['prior', 'Prior k(x, x′)'], ['post', 'Posterior covariance']], onChange: v => { s.heat = v; heat(); save(); draw(); } });
      const met = PG.ui.metrics(railBox, ['log p(y | X)', 'Data fit', 'Complexity']);
      const note = PG.ui.note(railBox, '');
      const NAMES = { amp: 'Amplitude σ_f', ell: 'Length scale ℓ', period: 'Period p', slope: 'Slope sd σ_v', bias: 'Offset sd σ_b', noise: 'Noise sd σ_n' };
      function params() {
        gp.innerHTML = '';
        for (const p of A.KPARAMS[s.kind].concat(['noise'])) { const [lo, hi] = A.BOUNDS[p]; ctl[p] = PG.ui.slider(gp, Object.assign({ label: NAMES[p], value: s.th[p], fmt: v => v.toPrecision(3), onInput: v => { stopFit(); s.th[p] = v; refit(true); } }, logS(lo, hi))); }
      }
      params();
      L.stage.className = 'pg-stage by-gp';
      const main = PG.canvas(L.stage, { label: 'Gaussian process: observations, posterior mean, 95% band and sampled functions', cls: 'by-main', drag: true });
      const hm = PG.canvas(L.stage, { label: 'Covariance heat map: k(x, x′) or the posterior covariance on a grid. Arrow keys move between cells.', cls: 'by-small' });
      const lm = PG.canvas(L.stage, { label: 'Log marginal likelihood over two hyperparameters, with the path of the fit', cls: 'by-small' });
      function makeZ() { const r = M.rng(1000 + s.zseed); Z = Array.from({ length: 5 }, () => GRID.map(() => r.normal())); }
      function load() { const D = A.gpData(s.preset, st.seed); X = D.X; Y = D.y; ver++; stopFit(); trail = []; insp.pin(null); refit(true); }
      // explain modes: the place x* (◆), the replay step (observations used), the guessing round
      const X3 = { gx: 0.35, rev: 0, lastN: -1, cache: null, opts: null, res: null, r: M.rng(77 + st.seed) };
      function refit(landToo) {
        try { model = A.gpFit(X, Y, s.kind, s.th); err = ''; } catch (e) { model = null; err = 'The kernel matrix is not positive definite here: raise the noise.'; }
        if (model) { post = A.gpGridPosterior(model, GRID); sample(); heat(); }
        if (landToo) { clearTimeout(landT); landT = setTimeout(() => { landscape(); draw(); }, fitting ? 600 : 120); }
        // the data or the settings changed: a guess starts over, a replay follows the newest observation
        X3.cache = null; if (st.mx === 'guess') { st.guess = null; X3.res = null; }
        if (X.length !== X3.lastN) { X3.lastN = X.length; if (st.mx === 'story') { stopStory(); X3.rev = X.length; } }
        X3.rev = Math.min(X3.rev, X.length);
        metrics(); save(); draw(); insp.refresh();
        if (fitting || dragI >= 0) renderSoon(); else renderMx();
      }
      function sample() { samples = model && post ? A.gpSamples(post, Z.slice(0, s.ns)) : []; X3.cache = null; }
      // what the main plot shows: the fit on all observations, or in the Storyteller on the first t of them
      function vfit() {
        if (!model) return null;
        if (st.mx !== 'story' || X3.rev >= X.length) return { m: model, post, samples, t: X.length };
        if (!X3.cache || X3.cache.t !== X3.rev) {
          let m2 = null; try { m2 = A.gpFit(X.slice(0, X3.rev), Y.slice(0, X3.rev), s.kind, s.th); } catch (e) { m2 = null; }
          const p2 = m2 ? A.gpGridPosterior(m2, GRID) : null;
          X3.cache = { t: X3.rev, m: m2, post: p2, samples: p2 ? A.gpSamples(p2, Z.slice(0, s.ns)) : [] };
        }
        return X3.cache.m ? X3.cache : null;
      }
      const gHid = () => st.mx === 'guess' && st.guess == null;
      function heat() { if (!model) { heatS = null; return; } heatS = s.heat === 'prior' ? HG.map(a => HG.map(b => model.k(a, b))) : A.gpGridPosterior(model, HG).S; }
      const axesOf = () => [A.KPARAMS[s.kind].includes('ell') ? 'ell' : 'slope', 'noise'];
      function landscape() {
        const [pa, pb] = axesOf(), n = 22, ba = A.BOUNDS[pa], bb = A.BOUNDS[pb], vals = [];
        const la = [Math.log10(ba[0]), Math.log10(ba[1])], lb = [Math.log10(bb[0]), Math.log10(bb[1])];
        for (let j = 0; j < n; j++) { const row = []; for (let i = 0; i < n; i++) { const th = Object.assign({}, s.th, { [pa]: Math.pow(10, la[0] + (la[1] - la[0]) * (i + 0.5) / n), [pb]: Math.pow(10, lb[0] + (lb[1] - lb[0]) * (j + 0.5) / n) }); let v = NaN; try { v = X.length ? A.gpFit(X, Y, s.kind, th).lml : NaN; } catch (e) { v = NaN; } row.push(v); } vals.push(row); }
        land = { pa, pb, la, lb, n, vals };
      }
      function metrics() {
        if (!model) { met.set('–', '–', '–'); note.textContent = err; return; }
        met.set(F(model.lml, 2), X.length ? F(-0.5 * model.fit, 2) : '–', X.length ? F(-0.5 * model.logdet, 2) : '–');
        note.textContent = X.length ? `log p(y | X) = data fit − ½ log|K + σ²I| − (n/2) log 2π, with n = ${X.length}. Higher is better; a too-wiggly kernel pays in the complexity term.` + (model.jitter ? ' (A tiny jitter was added to keep K positive definite.)' : '') : 'No observations: the picture shows the prior. Click "+ Add" and click the plot.';
      }
      function stopFit() { if (fitting) cancelAnimationFrame(fitting); fitting = 0; fitB.textContent = 'Fit by marginal likelihood'; }
      function startFit() {
        if (fitting) { stopFit(); landscape(); draw(); return; }
        if (X.length < 2) { note.textContent = 'Add at least two observations first.'; return; }
        trail = [Object.assign({}, s.th)];
        const sync = () => A.KPARAMS[s.kind].concat(['noise']).forEach(p => ctl[p] && ctl[p].set(s.th[p], true));
        if (PG.reduced()) { const o = A.gpOptimize(X, Y, s.kind, s.th, { maxIt: 600 }); s.th = Object.assign({}, o.th); trail = o.trail; sync(); refit(true); return; }
        let so = { th: Object.assign({}, s.th), lr: 0.3 };
        fitB.textContent = 'Stop';
        const loop = () => {
          let done = false;
          for (let k = 0; k < 2 && !done; k++) { try { so = A.gpAscentStep(X, Y, s.kind, so); } catch (e) { done = true; break; } trail.push(Object.assign({}, so.th)); if (so.done || so.gain < 1e-9 || trail.length > 600) done = true; }
          s.th = Object.assign({}, so.th); sync(); refit(false);
          if (done) { fitting = 0; fitB.textContent = 'Fit by marginal likelihood'; landscape(); draw(); insp.refresh(); } else fitting = requestAnimationFrame(loop);
        };
        fitting = requestAnimationFrame(loop);
      }
      const hoverX = () => { const a = insp.active(); return a && a.kind === 'x' ? a.x : a && a.kind === 'obs' && X[a.id] != null ? X[a.id] : a && a.kind === 'cell' ? HG[a.i] : null; };
      function heatColor(t, C) { return t >= 0 ? PG.mix(C.surface, C.purple, Math.min(1, t)) : PG.mix(C.surface, C.orange, Math.min(1, -t)); }
      function draw() {
        const C = PG.col(), sel = insp.active();
        if (main.visible()) {
          const { ctx, w, h } = main.fit(), v = PG.view(BOX, w, h, { pad: 10 }); main.v = v;
          ctx.fillStyle = C.surface; ctx.fillRect(0, 0, w, h);
          ctx.strokeStyle = C.line; ctx.lineWidth = 1; [-1, -0.5, 0, 0.5, 1].forEach(t => { ctx.beginPath(); ctx.moveTo(v.X(t), 0); ctx.lineTo(v.X(t), h); ctx.stroke(); PG.text(ctx, String(t), v.X(t) + 3, h - 8, { C, size: 10, color: C.ink2 }); });
          ctx.beginPath(); ctx.moveTo(0, v.Y(0)); ctx.lineTo(w, v.Y(0)); ctx.stroke();
          const VF = vfit(), hid = gHid();
          if (VF && !hid) {
            const post = VF.post, sd = post.S.map((r, i) => Math.sqrt(Math.max(0, r[i])));
            ctx.beginPath(); GRID.forEach((g, i) => ctx.lineTo(v.X(g), Math.max(-40, v.Y(post.mean[i] + 1.96 * sd[i])))); for (let i = GRID.length - 1; i >= 0; i--) ctx.lineTo(v.X(GRID[i]), Math.min(h + 40, v.Y(post.mean[i] - 1.96 * sd[i]))); ctx.closePath(); ctx.fillStyle = PG.rgba(C.blue, 0.16); ctx.fill();
            const sc = [C.teal, C.gold, C.rose, C.green, C.orange];
            VF.samples.forEach((f, k) => curve(ctx, v, GRID, f, PG.rgba(sc[k % 5], 0.9), 1.5));
            curve(ctx, v, GRID, post.mean, C.blue, 3);
          }
          if (mxOn()) {   // the place x* (◆) of the explain modes
            const px = v.X(X3.gx); ctx.strokeStyle = C.ink; ctx.lineWidth = 1.4; ctx.setLineDash([4, 3]); ctx.beginPath(); ctx.moveTo(px, 22); ctx.lineTo(px, h); ctx.stroke(); ctx.setLineDash([]);
            PG.text(ctx, `x* = ${F(X3.gx, 2)}${hid ? ': what is μ(x*)?' : ''}`, px + 4, 30, { C, size: 11, bold: true, halo: true });
            if (VF && !hid) { const e = VF.m.explain(X3.gx); PG.text(ctx, '◆', v.X(X3.gx), v.Y(e.mean), { C, size: 16, align: 'center', halo: true, color: C.ink }); }
          }
          if (model && post && !mxOn()) {
            const hx = hoverX();
            if (hx != null) {
              const kx = GRID.map(g => model.k(hx, g)), kmax = Math.max(1e-12, ...kx.map(Math.abs)), base = BOX.y0 + 0.08, ht = 1.1;
              ctx.beginPath(); GRID.forEach((g, i) => ctx.lineTo(v.X(g), v.Y(base + ht * kx[i] / kmax))); ctx.lineTo(v.X(GRID[GRID.length - 1]), v.Y(base)); ctx.lineTo(v.X(GRID[0]), v.Y(base)); ctx.closePath(); ctx.fillStyle = PG.rgba(C.teal, 0.22); ctx.fill();
              curve(ctx, v, GRID, kx.map(k => base + ht * k / kmax), C.teal, 1.6);
              PG.text(ctx, `k(${F(hx, 2)}, x′), scaled: how much x′ co-varies with x`, v.X(-1.05), v.Y(base + ht) - 8, { C, size: 10.5, halo: true, color: C.teal });
              ctx.strokeStyle = PG.rgba(C.ink, 0.6); ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(v.X(hx), 0); ctx.lineTo(v.X(hx), h); ctx.stroke(); ctx.setLineDash([]);
              if (sel && sel.kind === 'cell') { const x2 = HG[sel.j]; ctx.strokeStyle = PG.rgba(C.orange, 0.8); ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(v.X(x2), 0); ctx.lineTo(v.X(x2), h); ctx.stroke(); ctx.setLineDash([]); }
              if (X.length) { const e = model.explain(hx); ctx.beginPath(); ctx.arc(v.X(hx), v.Y(e.mean), 5.5, 0, 7); ctx.fillStyle = C.surface; ctx.fill(); ctx.strokeStyle = C.blue; ctx.lineWidth = 2.5; ctx.stroke(); }
            }
          }
          const sp = sel && sel.kind === 'obs' ? sel.id : -1, used = VF && st.mx === 'story' ? VF.t : X.length;
          X.forEach((x, i) => { ctx.beginPath(); ctx.arc(v.X(x), v.Y(Y[i]), 5, 0, 7); if (i < used) { ctx.fillStyle = C.ink; ctx.fill(); ctx.strokeStyle = C.surface; ctx.lineWidth = 1.5; } else { ctx.strokeStyle = PG.rgba(C.ink, 0.45); ctx.lineWidth = 1.5; } ctx.stroke(); if (i === sp || i === dragI || (st.mx === 'story' && i === used - 1)) { ctx.beginPath(); ctx.arc(v.X(x), v.Y(Y[i]), 10, 0, 7); ctx.strokeStyle = C.ink; ctx.lineWidth = 2; ctx.stroke(); } });
          PG.text(ctx, st.mx === 'story' ? `Conditioned on the first ${used} of ${X.length} observations (hollow: not yet used)` : hid ? `${A.KERNELS[s.kind]} kernel · the posterior is hidden until you guess` : `${A.KERNELS[s.kind]} kernel · mean μ(x) (blue), 95% band, ${s.ns} sampled function${s.ns === 1 ? '' : 's'}`, 10, 14, { C, size: 12, bold: true, halo: true, color: C.ink });
          if (err) PG.text(ctx, err, w / 2, h / 2, { C, size: 13, align: 'center', halo: true, color: C.warn });
        }
        if (hm.visible()) {
          const { ctx, w, h } = hm.fit(); ctx.fillStyle = C.surface; ctx.fillRect(0, 0, w, h);
          const side = Math.min(w - 30, h - 34), ox = (w - side) / 2 + 8, oy = 22, n = HG.length, cs = side / n; hm.geo = { ox, oy, cs, n };
          if (heatS) {
            const mx = Math.max(1e-12, ...heatS.map(r => Math.max(...r.map(Math.abs))));
            for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { ctx.fillStyle = heatColor(heatS[i][j] / mx, C); ctx.fillRect(ox + j * cs, oy + i * cs, cs + 0.6, cs + 0.6); }
            const hx = hoverX();
            if (hx != null) { const i = Math.round((hx + 1.1) / 2.2 * (n - 1)); ctx.strokeStyle = C.ink; ctx.lineWidth = 1.6; ctx.strokeRect(ox, oy + i * cs, side, cs); if (sel && sel.kind === 'cell') { ctx.strokeStyle = C.orange; ctx.strokeRect(ox + sel.j * cs, oy, cs, side); } }
            PG.text(ctx, s.heat === 'prior' ? 'prior covariance k(x, x′)' : 'posterior covariance of f(x), f(x′)', 8, 10, { C, size: 10.5, bold: true, color: C.ink2 });
            PG.text(ctx, 'x′ →', ox + side - 2, oy + side + 8, { C, size: 10, align: 'right', color: C.ink2 }); PG.text(ctx, '↓ x', ox - 4, oy + 6, { C, size: 10, align: 'right', color: C.ink2 });
            PG.text(ctx, `max ${F(mx, 3)}`, w - 6, 10, { C, size: 10, align: 'right', color: C.ink2 });
          }
        }
        if (lm.visible()) {
          const { ctx, w, h } = lm.fit(); ctx.fillStyle = C.surface; ctx.fillRect(0, 0, w, h);
          if (!land || !X.length) { PG.text(ctx, X.length ? 'Computing the marginal likelihood…' : 'Add observations to see the marginal likelihood.', w / 2, h / 2, { C, size: 11.5, align: 'center', color: C.ink2 }); }
          else {
            const pad = 30, v = PG.view({ x0: land.la[0], x1: land.la[1], y0: land.lb[0], y1: land.lb[1] }, w, h, { pad }); lm.v = v;
            const fin = [].concat(...land.vals).filter(isFinite), hi = Math.max(...fin), lo = Math.max(Math.min(...fin), hi - 60), cw = (v.X(land.la[1]) - v.X(land.la[0])) / land.n, chh = (v.Y(land.lb[0]) - v.Y(land.lb[1])) / land.n;
            land.vals.forEach((row, j) => row.forEach((val, i) => { ctx.fillStyle = isFinite(val) ? PG.seq((val - lo) / (hi - lo || 1), C) : C.sunk; ctx.fillRect(v.X(land.la[0]) + i * cw, v.Y(land.lb[0]) - (j + 1) * chh, cw + 0.6, chh + 0.6); }));
            const P2 = th => [v.X(Math.log10(th[land.pa])), v.Y(Math.log10(th[land.pb]))];
            if (trail.length > 1) { ctx.beginPath(); trail.forEach((th, k) => { const [px, py] = P2(th); k ? ctx.lineTo(px, py) : ctx.moveTo(px, py); }); ctx.strokeStyle = C.ink; ctx.lineWidth = 1.8; ctx.stroke(); const [sx, sy] = P2(trail[0]); ctx.beginPath(); ctx.arc(sx, sy, 3.5, 0, 7); ctx.fillStyle = C.ink; ctx.fill(); }
            const [cx, cy] = P2(s.th); ctx.beginPath(); ctx.arc(cx, cy, 6, 0, 7); ctx.fillStyle = C.rose; ctx.fill(); ctx.strokeStyle = C.surface; ctx.lineWidth = 2; ctx.stroke();
            PG.text(ctx, `log p(y | X) over ${NAMES[land.pa]} and ${NAMES[land.pb]} (log axes, other settings fixed) · click to jump`, 8, 10, { C, size: 10.5, bold: true, color: C.ink2 });
            PG.text(ctx, NAMES[land.pa] + ' →', w - pad, h - 9, { C, size: 10, align: 'right', color: C.ink2 }); PG.text(ctx, '↑ ' + NAMES[land.pb], 4, pad - 8, { C, size: 10, color: C.ink2 });
          }
        }
      }
      listen(main, {
        down: p => { if (s.click !== 'inspect') return false; const i = near(p); if (i < 0) return false; dragI = i; return true; },
        drag: p => { if (dragI < 0) return; const v = main.v; X[dragI] = M.clamp(v.ix(p.x), -1.05, 1.05); Y[dragI] = M.clamp(v.iy(p.y), -2.9, 2.9); ver++; refit(false); },
        up: () => { if (dragI >= 0) { const i = dragI; dragI = -1; refit(true); if (!mxOn()) insp.pin({ kind: 'obs', id: i }); } },
        click: p => {
          const v = main.v; if (!v) return; const x = M.clamp(v.ix(p.x), -1.05, 1.05), y = M.clamp(v.iy(p.y), -2.9, 2.9);
          if (s.click === 'add') { X.push(x); Y.push(y); ver++; stopFit(); refit(true); }
          else if (s.click === 'erase') { const i = near(p, 14); if (i >= 0) { X.splice(i, 1); Y.splice(i, 1); ver++; insp.pin(null); stopFit(); refit(true); } }
          else if (mxOn()) { X3.gx = +x.toFixed(3); if (st.mx === 'guess') { st.guess = null; X3.res = null; } draw(); renderMx(); insp.refresh(); }   // move x*
          else { const i = near(p); insp.toggle(i >= 0 ? { kind: 'obs', id: i } : { kind: 'x', id: x.toFixed(3), x }); draw(); }
        },
        hover: p => { const v = main.v; if (!v) return; if (s.click !== 'inspect') { main.el.style.cursor = s.click === 'add' ? 'copy' : 'pointer'; return; } const i = near(p); main.el.style.cursor = i >= 0 ? 'grab' : 'crosshair'; if (mxOn()) return; insp.hover(i >= 0 ? { kind: 'obs', id: i } : { kind: 'x', id: v.ix(p.x).toFixed(2), x: M.clamp(v.ix(p.x), -1.1, 1.1) }); if (!insp.pinned) drawSoon(); },
        leave: () => { if (mxOn()) return; insp.hover(null); drawSoon(); }
      });
      function near(p, rad) { const v = main.v; if (!v) return -1; let b = -1, bd = rad || 10; X.forEach((x, i) => { const d = Math.hypot(v.X(x) - p.x, v.Y(Y[i]) - p.y); if (d < bd) { bd = d; b = i; } }); return b; }
      const cellAt = p => { const g = hm.geo; if (!g) return null; const i = Math.floor((p.y - g.oy) / g.cs), j = Math.floor((p.x - g.ox) / g.cs); return i >= 0 && j >= 0 && i < g.n && j < g.n ? { kind: 'cell', id: i + ',' + j, i, j } : null; };
      listen(hm, { hover: p => { insp.hover(cellAt(p)); if (!insp.pinned) drawSoon(); }, click: p => { const c = cellAt(p); if (c) { insp.toggle(c); draw(); } }, leave: () => { insp.hover(null); drawSoon(); } });
      // keyboard: the arrow keys move the pinned cell (Enter pins the middle one)
      hm.el.addEventListener('keydown', e => {
        const g = hm.geo; if (!g) return;
        const d = { ArrowLeft: [0, -1], ArrowRight: [0, 1], ArrowUp: [-1, 0], ArrowDown: [1, 0] }[e.key];
        if (!d && e.key !== 'Enter' && e.key !== ' ') return;
        e.preventDefault();
        const s0 = insp.pinned && insp.pinned.kind === 'cell' ? insp.pinned : null, m = g.n >> 1;
        const i = s0 && d ? Math.max(0, Math.min(g.n - 1, s0.i + d[0])) : s0 ? s0.i : m, j = s0 && d ? Math.max(0, Math.min(g.n - 1, s0.j + d[1])) : s0 ? s0.j : m;
        insp.pin({ kind: 'cell', id: i + ',' + j, i, j }); draw();
      });
      const landAt = p => { const v = lm.v; if (!v || !land) return null; const a = v.ix(p.x), b = v.iy(p.y); if (a < land.la[0] || a > land.la[1] || b < land.lb[0] || b > land.lb[1]) return null; return { kind: 'lml', id: a.toFixed(2) + ',' + b.toFixed(2), a: Math.pow(10, a), b: Math.pow(10, b) }; };
      listen(lm, { hover: p => insp.hover(landAt(p)), leave: () => insp.hover(null),
        click: p => { const q = landAt(p); if (!q) return; stopFit(); s.th[land.pa] = +q.a.toPrecision(3); s.th[land.pb] = +q.b.toPrecision(3); [land.pa, land.pb].forEach(k => ctl[k] && ctl[k].set(s.th[k], true)); trail = []; refit(true); } });
      makeZ();
      if (RS && RS.X) { X = RS.X.slice(); Y = RS.Y.slice(); ver++; refit(true); } else load();   // back from another topic: the same points
      function kernelTex() {
        const t = s.th, n = (v) => T.n(v, 3);
        const lin = `${n(t.bias)}^2+${n(t.slope)}^2\\,x x'`, per = `${n(t.amp)}^2\\exp\\!\\Big(-\\frac{2\\sin^2(\\pi|x-x'|/${n(t.period)})}{${n(t.ell)}^2}\\Big)`;
        return { rbf: `k(x,x')=${n(t.amp)}^2\\exp\\!\\Big(-\\frac{(x-x')^2}{2\\cdot ${n(t.ell)}^2}\\Big)`, matern: `k(x,x')=${n(t.amp)}^2\\Big(1+\\frac{\\sqrt3\\,|x-x'|}{${n(t.ell)}}\\Big)e^{-\\sqrt3|x-x'|/${n(t.ell)}}`, periodic: `k(x,x')=${per}`, linear: `k(x,x')=${lin}`, sum: `k(x,x')=${lin}+${per}` }[s.kind];
      }
      const KDESC = { rbf: 'The radial basis function (RBF) kernel makes very smooth functions; ℓ sets how far apart two inputs can be and still move together.', matern: 'The Matérn 3/2 kernel makes rougher functions (once differentiable), closer to many real signals.', periodic: 'The periodic kernel repeats with period p: inputs a whole period apart are perfectly correlated.', linear: 'The linear kernel gives straight lines: Bayesian linear regression with an offset and a slope.', sum: 'Adding kernels adds functions: a straight trend plus a repeating season.' };
      /* ---------- explain modes: the posterior at x* as a block diagram, and the sums behind it ---------- */
      function gpDiagram(m, x) {
        const D = PG.dg({ sel: selBox() }), e = m.explain(x), n = m.n, w = 140, XX = [8, 172, 336, 500], y1 = 30, y2 = 116, hh = 50, sd = Math.sqrt(e.var);
        const ys = Y.slice(0, n), mxa = n ? Math.max(...e.alpha.map(Math.abs)) : 0, mxk = n ? Math.max(...e.kstar) : 0, sw = e.w.reduce((a, v) => a + v, 0);
        let h = D.lab(8, 18, 'from the observations (once)', 'h', 'start') + D.lab(8, 104, 'at the place x* (for every x)', 'h', 'start');
        h += D.edge(XX[0] + w, y1 + 25, XX[1], y1 + 25, true) + D.edge(XX[1] + w, y1 + 25, XX[2], y1 + 25, true) + D.edge(XX[2] + w, y1 + 25, XX[3], y1 + 25, true)
          + D.edge(XX[0] + w, y2 + 25, XX[1], y2 + 25, true) + D.edge(XX[1] + w, y2 + 25, XX[2], y2 + 25, true) + D.edge(XX[2] + w, y2 + 25, XX[3], y2 + 25, true)
          + D.edge(XX[1] + w, y1 + 42, XX[2], y2 + 8) + D.edge(XX[1] + w, y2 + 8, XX[3], y1 + 42);
        h += D.node('gdata', XX[0], y1, w, hh, 'blue', `${n} observation${n === 1 ? '' : 's'}`, n ? `y from ${F(Math.min(...ys), 2)} to ${F(Math.max(...ys), 2)}` : 'none: the prior')
          + D.node('gK', XX[1], y1, w, hh, 'teal', 'K + σₙ²I', n ? `${n}×${n}, σₙ² = ${F(s.th.noise ** 2, 3)}` : 'empty')
          + D.node('galpha', XX[2], y1, w, hh, 'purple', 'α = (K + σₙ²I)⁻¹y', n ? `largest |αᵢ| ${F(mxa, 3)}` : 'empty')
          + D.node('gmu', XX[3], y1, w, hh, 'blue', 'μ(x*) = k*ᵀα', F(e.mean, 4))
          + D.node('gx', XX[0], y2, w, hh, 'slate', `x* = ${F(x, 2)}`, 'click plot to move')
          + D.node('gks', XX[1], y2, w, hh, 'teal', 'k* = k(x*, X)', n ? `largest ${F(mxk, 3)}` : 'empty')
          + D.node('gw', XX[2], y2, w, hh, 'purple', 'w = (K + σₙ²I)⁻¹k*', n ? `Σ wᵢ = ${F(sw, 3)}` : 'empty')
          + D.node('gvar', XX[3], y2, w, hh, 'rose', 'σ² = k(x*, x*) − k*ᵀw', `${F(e.var, 4)} (σ ${F(sd, 3)})`);
        h += D.lab(8, 186, `95% band at x*: μ ± 1.96σ = [${F(e.mean - 1.96 * sd, 3)}, ${F(e.mean + 1.96 * sd, 3)}]`, 's', 'start');
        return D.svg(194, h, 'Gaussian process posterior at one place as a block diagram');
      }
      function gpSums(m, x) {
        const e = m.explain(x), n = m.n, idx = [...Array(n).keys()].sort((a, b) => Math.abs(e.contrib[b]) - Math.abs(e.contrib[a])), top = idx.slice(0, 8).sort((a, b) => X[a] - X[b]), rest = idx.slice(8);
        const terms = top.map(i => [e.contrib[i], '#' + i, e.contrib[i] >= 0 ? 'purple' : 'orange', 'gcol']);
        if (rest.length) terms.push([rest.reduce((a, i) => a + e.contrib[i], 0), `${rest.length} more`, 'slate', 'gcol']);
        return colSvg(terms, [e.mean, 'μ(x*)', 'blue', 'gmu'], 'The mean adds up, one term per observation', n ? `the ${n} terms wᵢyᵢ (largest 8 shown, by x) add up to ${F(e.mean, 4)}` : 'No observations: μ(x*) = 0, the prior mean')
          + stackSvg([{ label: 'k(x*, x*)', parts: [[e.reduce, 'teal', 'explained', 'gred'], [e.var, 'rose', 'left σ²', 'gvar']], total: `= ${F(e.kxx, 3)}` }], 'The variance: prior variance = explained by the data + what is left');
      }
      function gpPanel() {
        const VF = vfit(), sc = scoreOf();
        if (!VF) return `<p class="by-cap">${esc(err || 'No model.')}</p>`;
        if (st.mx === 'detective') return head(`Gaussian process at x* · <b>${A.KERNELS[s.kind]}</b>`, 'click any box') + gpDiagram(VF.m, X3.gx) + gpSums(VF.m, X3.gx);
        if (st.mx === 'story') {
          const t = VF.t, n = X.length, e = VF.m.explain(X3.gx);
          let cap = !n ? 'Add observations first (pick a dataset or "+ Add"), then replay them.' : !t ? `Step 0: no observations, so the posterior is the prior: mean 0, sd ${F(Math.sqrt(e.var), 3)} at x*. Press Step › to add observation 1.` : '';
          if (t) { let p0 = null; try { p0 = A.gpFit(X.slice(0, t - 1), Y.slice(0, t - 1), s.kind, s.th).explain(X3.gx); } catch (er) { p0 = null; } cap = `Observation ${t} at x = ${F(X[t - 1], 2)}, y = ${F(Y[t - 1], 2)}: at x* the mean moved ${p0 ? `from ${F(p0.mean, 3)} ` : ''}to ${F(e.mean, 3)} and the sd ${p0 ? `went from ${F(Math.sqrt(p0.var), 3)} ` : ''}to ${F(Math.sqrt(e.var), 3)}.`; }
          return bar2(n && t >= n, `observation ${t} of ${n}`) + `<p class="by-cap">${cap}</p>` + head(`Conditioned on ${t} observation${t === 1 ? '' : 's'}`, 'click any box') + gpDiagram(VF.m, X3.gx) + gpSums(VF.m, X3.gx);
        }
        if (!X.length) return '<p class="by-cap">Add observations first (pick a dataset or "+ Add"), then guess the posterior mean at x*.</p>';
        const e = model.explain(X3.gx), near1 = X.reduce((b, x, i) => (Math.abs(x - X3.gx) < Math.abs(X[b] - X3.gx) ? i : b), 0), ybar = Y.reduce((a, v) => a + v, 0) / Y.length;
        const answer = ok => verdict(ok, X3.res ? `${ok ? 'Right' : 'Not this time'}: μ(x*) = <b>${F(e.mean, 2)}</b>; you picked ${F(X3.res.pick, 2)}. Score ${sc[0]} of ${sc[1]}. <button type="button" class="btn primary" data-act="next">Another place</button>` : 'Not this time: μ(x*) = 0.00; you picked 0.00. Score 0 of 0. <button type="button" class="btn">Another place</button>') + head('Why', 'click any box') + gpDiagram(model, X3.gx) + gpSums(model, X3.gx);
        if (X3.res) return answer(X3.res.ok);
        X3.opts = A.guessOptions(e.mean, [0, Y[near1], ybar], 0.1);
        if (X3.opts.length < 3) X3.opts = A.guessOptions(e.mean, [0, Y[near1], ybar, e.mean + 0.5, e.mean - 0.5], 0.1);   // too few distinct choices
        const card = PG.guessCard({ question: 'Guess first: what is the posterior mean μ(x*) at the dashed line?', options: X3.opts.map((o, i) => [String(i), F(o.v, 2), 'blue']), score: sc })
          .replace('</p>', `</p><p class="by-gx">Look at the observations near x* = ${F(X3.gx, 2)} and at the kernel's length scale. Far from the data the mean falls back to the prior mean, 0. Click the plot to choose another place.</p>`);
        return guessWrap(answer(false), card);
      }
      function gpCard(id) {
        if (gHid()) return null;
        const VF = vfit(); if (!VF) return null;
        const m = VF.m, x = X3.gx, e = m.explain(x), n = m.n, C = PG.col(), sd = Math.sqrt(e.var), K = { kicker: `Gaussian process at x* = ${F(x, 2)}` };
        const order = [...Array(n).keys()].sort((a, b) => Math.abs(e.contrib[b]) - Math.abs(e.contrib[a]));
        if (id === 'gdata') return Object.assign(K, { title: `${n} observation${n === 1 ? '' : 's'}`, color: C.blue, body: '<p>The inputs X and targets y the posterior is conditioned on' + (st.mx === 'story' ? ', the first t in the replay' : '') + '. The prior mean is 0 everywhere, so the targets pull the mean away from 0.</p>', rows: X.slice(0, Math.min(n, 8)).map((xx, i) => [`#${i}: x = ${F(xx, 2)}`, `y = ${F(Y[i], 3)}`]).concat(n > 8 ? [['…', `${n - 8} more`]] : []) });
        if (id === 'gK') return Object.assign(K, { title: 'The kernel matrix K + σₙ²I', color: C.teal, body: '<p>Entry (i, j) says how strongly f(xᵢ) and f(xⱼ) co-vary under the prior; the noise variance on the diagonal says how much each observation can miss the function. It is factored once (Cholesky), and the factor serves every x*.</p>', tex: [kernelTex(), `[K+\\sigma_n^2I]_{ij}=k(x_i,x_j)+\\sigma_n^2\\,\\delta_{ij}`], rows: n ? [['size', `${n} × ${n}`], ['diagonal k(xᵢ, xᵢ) + σₙ²', F(m.K[0][0], 4)], ['log determinant log|K + σₙ²I|', F(m.logdet, 3)]] : [['size', 'empty: no observations']] });
        if (id === 'galpha') return Object.assign(K, { title: 'α = (K + σₙ²I)⁻¹y', color: C.purple, body: '<p>One linear solve with the targets. α does not depend on x*, so the mean anywhere is a dot product with it: μ(x) = k(x, X)α. The marginal likelihood\'s data-fit term is −½ yᵀα.</p>', tex: n ? `-\\tfrac12 y^\\top\\alpha=${T.n(-0.5 * m.fit, 3)}` : '\\alpha=\\text{empty}', rows: order.slice(0, 6).map(i => [`α${i}`, F(e.alpha[i], 4)]) });
        if (id === 'gmu' || id === 'gcol') {
          const kv = order.slice(0, 4).map(i => `${T.n(e.w[i], 3)}\\cdot${T.n(Y[i], 2)}`).join('+') + (n > 4 ? '+\\dots' : '');
          return Object.assign(K, { title: `μ(x*) = ${F(e.mean, 4)}`, color: C.blue, body: '<p>The mean is a weighted sum of the observed y values. The weights come from how strongly x* co-varies with each observation (k*), corrected for how the observations co-vary with each other (K). The columns in the panel are the terms wᵢyᵢ.</p>', tex: n ? [`\\mu(x^*)=k_*^\\top\\alpha=\\sum_i w_i y_i=${kv}=${T.n(e.mean, 4)}`] : ['\\mu(x^*)=0\\quad\\text{(the prior mean)}'], rows: [['obs: wᵢ · yᵢ', 'wᵢyᵢ']].concat(order.slice(0, 6).map(i => [`#${i}: ${F(e.w[i], 3)} · ${F(Y[i], 2)}`, F(e.contrib[i], 4)])) });
        }
        if (id === 'gx') return Object.assign(K, { title: `x* = ${F(x, 3)}`, color: C.slate, body: '<p>The place where the posterior is computed. Click anywhere on the plot to move it: the top row of the diagram stays the same, the bottom row changes.</p>', rows: [['nearest observation', n ? `x = ${F(X[[...Array(n).keys()].reduce((b, i) => (Math.abs(X[i] - x) < Math.abs(X[b] - x) ? i : b), 0)], 3)}` : 'none']] });
        if (id === 'gks') return Object.assign(K, { title: 'k* = k(x*, X)', color: C.teal, body: '<p>The prior covariance of f(x*) with f at each observed input: near observations score high, far ones near 0 (how fast it falls is set by the length scale).</p>', tex: `k_*=\\big(k(x^*,x_1),\\dots,k(x^*,x_n)\\big)`, rows: order.slice(0, 6).map(i => [`k(x*, x${i}), x${i} = ${F(X[i], 2)}`, F(e.kstar[i], 4)]) });
        if (id === 'gw') return Object.assign(K, { title: 'w = (K + σₙ²I)⁻¹k*', color: C.purple, body: '<p>The weight of each observation in the mean at x*. Close, isolated observations get large weights; two observations close to each other share theirs.</p>', tex: n ? `\\sum_i w_i=${T.n(e.w.reduce((a, v) => a + v, 0), 4)},\\quad k_*^\\top w=${T.n(e.reduce, 4)}` : 'w=\\text{empty}', rows: order.slice(0, 6).map(i => [`w${i}`, F(e.w[i], 4)]) });
        if (id === 'gvar' || id === 'gred') return Object.assign(K, { title: `σ²(x*) = ${F(e.var, 4)}`, color: C.rose, body: '<p>The variance starts at the prior variance k(x*, x*) and drops by what the observations explain, k*ᵀw. It does not depend on the y values at all: only on where the observations are.</p>', tex: [`\\sigma^2(x^*)=k(x^*,x^*)-k_*^\\top w=${T.n(e.kxx, 4)}-${T.n(e.reduce, 4)}=${T.n(e.var, 4)}`, `95\\%:\\ \\mu\\pm1.96\\,\\sigma=[${T.n(e.mean - 1.96 * sd, 3)},\\ ${T.n(e.mean + 1.96 * sd, 3)}]`] });
        return null;
      }
      function gpAct(a) {
        if (a === 'next') { X3.gx = +(-1.05 + 2.1 * X3.r()).toFixed(2); X3.res = null; st.guess = null; draw(); renderMx(); insp.refresh(); return; }
        const show = quick => { if (!quick) { draw(); renderMx(); insp.refresh(); } };
        if (a === 'play') {
          if (storyT) { stopStory(); renderMx(); return; }
          stopFit(); if (X3.rev >= X.length) X3.rev = 0;
          playStory(quick => { if (X3.rev >= X.length) return false; X3.rev++; show(quick); return X3.rev < X.length; }); return;
        }
        stopStory();
        if (a === 'reset') X3.rev = 0;
        if (a === 'fwd') X3.rev = Math.min(X.length, X3.rev + 1);
        if (a === 'back') X3.rev = Math.max(0, X3.rev - 1);
        show();
      }
      return {
        panel: gpPanel, card: gpCard, act: gpAct,
        guess(i) { const o = X3.opts && X3.opts[+i]; if (!o || X3.res || st.mx !== 'guess') return; const sc = scoreOf(); sc[1]++; if (o.right) sc[0]++; st.guess = o.v; X3.res = { pick: o.v, ok: o.right }; draw(); renderMx(); insp.refresh(); },
        mxIdle() { if (gHid()) return { kicker: 'Guess first', title: 'Make your guess', body: '<p>The Inspector opens after you guess. The posterior mean, its band and the sampled functions are hidden until then.</p>' }; const c = gpCard('gmu'); if (!c) return { title: 'No model', body: `<p>${esc(err || 'Add observations.')}</p>` }; c.foot = 'Click any box or column in the panel to see its math. Click the plot to move x*.'; return c; },
        box(id) { if (gHid()) return; stopStory(); insp.toggle({ kind: 'box', id }); renderMx(); },
        onMx() { X3.rev = X.length; X3.res = null; X3.cache = null; },
        draw, params: () => Object.assign({ gd: s.preset, k: s.kind, ns: s.ns, heat: s.heat }, ...A.KPARAMS[s.kind].concat(['noise']).map(p => ({ [p === 'period' ? 'per' : p]: s.th[p] }))),
        destroy() { stopFit(); clearTimeout(landT); }, snap: () => ({ X: X.slice(), Y: Y.slice() }),
        idle() {
          const C = PG.col(), m = model;
          return { kicker: 'Gaussian process regression', title: A.KERNELS[s.kind] + ' kernel', color: C.blue,
            body: `<p>A Gaussian process (GP) is a prior over functions: any finite set of values f(x₁), …, f(xₙ) is jointly Gaussian with covariance k(xᵢ, xⱼ). ${KDESC[s.kind]} Conditioning on the observations gives the posterior: its mean (blue) passes near the points, and its band widens away from them.</p><p>Hover the plot for μ(x) and σ²(x) with the numbers; hover the heat map for one entry of the covariance; "Fit by marginal likelihood" climbs the hill in the lower-right map.</p>`,
            tex: [kernelTex(), m && X.length ? `\\log p(y\\mid X)=\\underbrace{-\\tfrac12 y^\\top(K+\\sigma_n^2I)^{-1}y}_{${T.n(-0.5 * m.fit, 2)}}\\ \\underbrace{-\\tfrac12\\log|K+\\sigma_n^2I|}_{${T.n(-0.5 * m.logdet, 2)}}\\ -\\tfrac n2\\log 2\\pi=${T.n(m.lml, 2)}` : 'f\\sim\\mathcal{GP}(0,\\ k)'],
            rows: A.KPARAMS[s.kind].concat(['noise']).map(p => [NAMES[p], F(s.th[p], 4)]).concat(m && X.length ? [['observations n', String(X.length)]] : []) };
        },
        explain(sel) {
          const C = PG.col();
          if (!model) return { title: 'No model', body: `<p>${err}</p>` };
          if (sel.kind === 'x') {
            const x = sel.x, e = model.explain(x), sd = Math.sqrt(e.var), idx = X.map((_, i) => i).sort((a, b) => Math.abs(e.w[b]) - Math.abs(e.w[a]));
            const out = { kicker: `The place x = ${F(x, 2)}`, title: `μ = ${F(e.mean, 3)}, σ = ${F(sd, 3)}`, color: C.blue };
            if (!X.length) return Object.assign(out, { body: '<p>No observations yet, so the posterior is the prior: mean 0 and variance k(x, x).</p>', tex: `\\sigma^2(x)=k(x,x)=${T.n(e.kxx, 4)}` });
            const kv = idx.slice(0, 4).map(i => `${T.n(e.w[i], 3)}\\cdot${T.n(Y[i], 2)}`).join('+') + (X.length > 4 ? '+\\dots' : '');
            return Object.assign(out, {
              body: '<p>The mean is a weighted sum of the observed y values. The weights w = (K + σ_n²I)⁻¹k* come from how strongly x co-varies with each observation (k*), corrected for how the observations co-vary with each other (K). The variance starts at the prior k(x, x) and drops by what the observations explain.</p>',
              tex: [`\\mu(x)=k_*^\\top(K+\\sigma_n^2I)^{-1}y=\\sum_i w_i y_i=${kv}=${T.n(e.mean, 3)}`, `\\sigma^2(x)=k(x,x)-k_*^\\top(K+\\sigma_n^2I)^{-1}k_*=${T.n(e.kxx, 3)}-${T.n(e.reduce, 3)}=${T.n(e.var, 4)}`, `95\\%:\\ \\mu\\pm1.96\\,\\sigma=[${T.n(e.mean - 1.96 * sd, 2)},\\ ${T.n(e.mean + 1.96 * sd, 2)}]`],
              rows: [['obs: x · y', 'k(x, xᵢ) · wᵢ · wᵢyᵢ']].concat(idx.slice(0, 8).map(i => [`#${i}: ${F(X[i], 2)} · ${F(Y[i], 2)}`, `${F(e.kstar[i], 3)} · ${F(e.w[i], 3)} · ${F(e.w[i] * Y[i], 3)}`])).concat(X.length > 8 ? [['…', `${X.length - 8} more`]] : []),
              mini: (ctx, w, h) => { const v = PG.view({ x0: -1.1, x1: 1.1, y0: Math.min(-0.05, ...e.w) * 1.15, y1: Math.max(0.05, ...e.w) * 1.15 }, w, h, { pad: 12 }); ctx.strokeStyle = C.line; ctx.beginPath(); ctx.moveTo(0, v.Y(0)); ctx.lineTo(w, v.Y(0)); ctx.stroke(); X.forEach((xi, i) => { ctx.beginPath(); ctx.moveTo(v.X(xi), v.Y(0)); ctx.lineTo(v.X(xi), v.Y(e.w[i])); ctx.strokeStyle = e.w[i] >= 0 ? C.purple : C.orange; ctx.lineWidth = 3; ctx.stroke(); }); ctx.strokeStyle = C.ink; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(v.X(x), 0); ctx.lineTo(v.X(x), h); ctx.stroke(); ctx.setLineDash([]); PG.text(ctx, 'weight wᵢ of each observation at this x', 8, 9, { C, size: 10, color: C.ink2 }); } });
          }
          if (sel.kind === 'obs') {
            const i = sel.id; if (X[i] == null) return null;
            const e = model.explain(X[i]), lo = model.loo(i), kinv = lo.kinv, a = lo.alpha, looMu = lo.mean, looSd = Math.sqrt(lo.var);
            return { kicker: `Observation #${i}`, title: `x = ${F(X[i], 3)}, y = ${F(Y[i], 3)}`, color: C.ink,
              body: `<p>At its own x the posterior mean is ${F(e.mean, 3)} (σ = ${F(Math.sqrt(e.var), 3)}): with noise σ_n = ${F(s.th.noise, 3)} the mean does not have to pass through the point. Leaving this point out has a closed form for a GP, so you can see what the rest of the data predicts here.</p>`,
              tex: [`\\mu_{-i}=y_i-\\frac{\\alpha_i}{[(K+\\sigma_n^2I)^{-1}]_{ii}}=${T.n(Y[i], 3)}-\\frac{${T.n(a, 3)}}{${T.n(kinv, 3)}}=${T.n(looMu, 3)}`, `\\sigma^2_{-i}=\\frac{1}{[(K+\\sigma_n^2I)^{-1}]_{ii}}=${T.n(1 / kinv, 4)}\\quad(\\text{includes the noise})`],
              rows: [['αᵢ = [(K + σ²I)⁻¹y]ᵢ', F(a, 4)], ['posterior mean here', F(e.mean, 4)], ['leave-one-out prediction', `${F(looMu, 3)} ± ${F(1.96 * looSd, 3)}`], ['standardized leave-one-out (LOO) error', F((Y[i] - looMu) / looSd, 3)]] };
          }
          if (sel.kind === 'cell') {
            const a = HG[sel.i], b = HG[sel.j], kp = A.kernelParts(s.kind, s.th, a, b).k, kpa = model.k(a, a), kpb = model.k(b, b);
            const pS = A.gpGridPosterior(model, [a, b]).S;
            return { kicker: `Heat-map entry x = ${F(a, 2)}, x′ = ${F(b, 2)}`, title: `k = ${F(kp, 4)}`, color: C.purple,
              body: `<p>Row x of the matrix is the kernel row drawn at the bottom of the plot. The prior covariance depends only on the kernel; the posterior covariance shrinks wherever observations pin the function down.</p>`,
              tex: [kernelTex().replace(/x'/g, `(${T.n(b, 2)})`).replace(/\bx\b/g, `(${T.n(a, 2)})`).replace('k((', 'k((') + `=${T.n(kp, 4)}`],
              rows: [['prior k(x, x′)', F(kp, 4)], ['prior correlation', F(kp / Math.sqrt(kpa * kpb), 3)], ['posterior covariance', F(pS[0][1], 4)], ['posterior correlation', F(pS[0][1] / Math.sqrt(Math.max(1e-300, pS[0][0] * pS[1][1])), 3)]] };
          }
          if (sel.kind === 'lml') {
            const th = Object.assign({}, s.th, { [land.pa]: sel.a, [land.pb]: sel.b }); let m2 = null; try { m2 = A.gpFit(X, Y, s.kind, th); } catch (e) { m2 = null; }
            return { kicker: `${NAMES[land.pa]} = ${F(sel.a, 3)}, ${NAMES[land.pb]} = ${F(sel.b, 3)}`, title: m2 ? `log p(y | X) = ${F(m2.lml, 3)}` : 'not positive definite', color: C.rose,
              body: '<p>The marginal likelihood asks how probable the observed y are under the prior, with f integrated out. Too short a length scale (or too little noise) explains the data with a wiggly function and pays in complexity; too long a length scale misses the data. Click to use these values.</p>',
              rows: m2 ? [['data fit −½ yᵀ(K+σ²I)⁻¹y', F(-0.5 * m2.fit, 3)], ['complexity −½ log|K+σ²I|', F(-0.5 * m2.logdet, 3)], ['current log p(y | X)', F(model.lml, 3)]] : [] };
          }
          return null;
        }
      };
    }

    /* ================= (c) Markov chain Monte Carlo on 2-D targets ================= */
    function mountMCMC() {
      const s = { target: A.TARGETS[Q.tg] ? Q.tg : 'banana', sampler: A.SAMPLERS[Q.sm] ? Q.sm : 'mh', sigma: num(Q.sig, 0.6), eps: num(Q.eps, 0.25), L: num(Q.L, 15), epsM: num(Q.epsM, 0.4), follow: true, scrub: -1, start: null };
      if (s.sampler === 'gibbs') s.target = 'gauss';
      let ch = null, hist = null, marg = null, essC = { n: -1, v: [NaN, NaN] }, field = null;
      const NB = 44;
      // explain modes: a proposal made but not yet applied (Storyteller, Guess first), its replay stage, the guess
      const X4 = { pend: null, done: false, rev: 0, res: null };
      const SEQ = ['cur', 'b1', 'prop', 'b3', 'ratio', 'acc', 'u', 'dec'];
      const pendOn = () => st.mx === 'story' || st.mx === 'guess';
      function newPend() { X4.pend = ch.propose(); X4.done = false; X4.rev = 0; X4.res = null; st.guess = null; }
      const ensurePend = () => { if (ch && pendOn() && !X4.pend) newPend(); };
      function commitPend() { if (X4.pend && !X4.done) { ch.commit(X4.pend); X4.done = true; after(); } }
      const g1 = PG.ui.group(railBox, 'Target and sampler');
      const selT = PG.ui.select(g1, { label: 'Target density π(x)', value: s.target, options: Object.entries(A.TARGETS).map(([k, t]) => [k, t.name]), onChange: v => { s.target = v; if (s.sampler === 'gibbs' && v !== 'gauss') { s.sampler = 'mh'; segS.set('mh', true); samplerControls(); gnote.textContent = 'Gibbs sampling needs the conditional distributions, which this lab has only for the correlated Gaussian, so the sampler switched to Metropolis–Hastings.'; } else gnote.textContent = ''; s.start = null; field = null; newChain(); } });
      const segS = PG.ui.seg(g1, { label: 'Sampler', value: s.sampler, options: [['mh', 'Metropolis–Hastings'], ['gibbs', 'Gibbs'], ['hmc', 'Hamiltonian'], ['mala', 'Langevin']], onChange: v => { s.sampler = v; if (v === 'gibbs' && s.target !== 'gauss') { s.target = 'gauss'; selT.set('gauss', true); field = null; s.start = null; gnote.textContent = 'Gibbs sampling switched the target to the correlated Gaussian: it needs the conditional distributions.'; } else gnote.textContent = ''; samplerControls(); newChain(); } });
      const gnote = PG.ui.note(g1, '');
      const gS = PG.el(g1, 'div', 'by-rail');
      const runner = PG.runner(PG.ui.group(railBox, 'Run', { run: true }), { speeds: [['Slow', 0.06], ['Medium', 0.4], ['Fast', 8], ['Fastest', 80]], speed: 0,
        step: () => { ch.step(); return ch.samples.length < 150000; }, reset: () => newChain(), draw: () => after(), done: () => insp.refresh(), toEnd: () => { for (let i = 0; i < 3000; i++) ch.step(); }, visible: () => main.visible() });
      const gScrub = PG.ui.group(railBox, 'Scrub through the proposals');
      const scrub = PG.ui.slider(gScrub, { label: 'Proposal', min: 0, max: 1, value: 0, fmt: v => (ch && ch.recs.length ? '#' + (ch.recs[0].t + v + 1) : '–'), onInput: v => { if (!ch || !ch.recs.length) return; runner.stop(); s.follow = false; chkF.set(false, true); s.scrub = ch.recs[0].t + v; insp.pin(mxOn() ? null : { kind: 'rec', id: s.scrub }); draw(); renderMx(); insp.refresh(); } });
      const chkF = PG.ui.check(gScrub, { label: 'Follow the latest proposal', value: true, onChange: v => { s.follow = v; if (v) { s.scrub = -1; insp.pin(null); } after(); } });
      PG.ui.buttons(gScrub, [{ label: 'New random seed', onClick: () => { st.seed++; newChain(); } }]);
      PG.ui.note(gScrub, 'Click the plane to restart the chain from that point.');
      const met = PG.ui.metrics(railBox, ['Acceptance', 'ESS x₁ · x₂', 'Samples']);
      function samplerControls() {
        gS.innerHTML = '';
        const sl = (key, o) => PG.ui.slider(gS, Object.assign({ value: s[key], onInput: v => { s[key] = v; if (ch) { ch.o.sigma = s.sigma; ch.o.eps = s.eps; ch.o.L = s.L; ch.o.epsM = s.epsM; } if (X4.pend && !X4.done) { X4.pend = null; st.guess = null; X4.res = null; } save(); draw(); renderMx(); insp.refresh(); } }, o));
        if (s.sampler === 'mh') sl('sigma', Object.assign({ label: 'Proposal sd σ', fmt: v => v.toPrecision(3) }, logS(0.03, 6)));
        if (s.sampler === 'hmc') { sl('eps', Object.assign({ label: 'Step size ε', fmt: v => v.toPrecision(3) }, logS(0.01, 1.5))); sl('L', { label: 'Leapfrog steps L', min: 1, max: 60 }); }
        if (s.sampler === 'mala') sl('epsM', Object.assign({ label: 'Step size ε', fmt: v => v.toPrecision(3) }, logS(0.02, 2.5)));
        if (s.sampler === 'gibbs') PG.ui.note(gS, 'No tuning: each move draws one coordinate from its exact conditional distribution, so every move is accepted.');
      }
      samplerControls();
      L.stage.className = 'pg-stage by-rows';
      const main = PG.canvas(L.stage, { label: 'The target density with the chain, its proposals and the marginal histograms', cls: 'by-main' });
      const tr = PG.canvas(L.stage, { label: 'Trace plots of x₁ and x₂', cls: 'by-small' });
      function newChain() {
        runner.stop();
        const T0 = A.TARGETS[s.target];
        ch = A.makeChain({ target: s.target, sampler: s.sampler, sigma: s.sigma, eps: s.eps, L: s.L, epsM: s.epsM, seed: st.seed, start: s.start || T0.start, maxRec: 5000 });
        hist = { done: 0, x: new Float64Array(NB), y: new Float64Array(NB) };
        marg = [A.marginal(s.target, 0, NB), A.marginal(s.target, 1, NB)];
        essC = { n: -1, v: [NaN, NaN] }; s.scrub = -1; s.follow = true; chkF.set(true, true); insp.pin(null);
        X4.pend = null; X4.done = false; X4.rev = 0; X4.res = null; st.guess = null; stopStory();
        if (st.mx === 'detective') ch.step();   // Detective always has a proposal to show
        after();
      }
      function recAt(t) { if (!ch || !ch.recs.length) return null; const i = t - ch.recs[0].t; return ch.recs[i] || null; }
      function after() {
        if (!ch) return;
        const n = ch.recs.length; scrub.input.max = String(Math.max(1, n - 1));
        if (s.follow) scrub.set(Math.max(0, n - 1), true); else if (s.scrub >= 0) scrub.set(M.clamp(s.scrub - (n ? ch.recs[0].t : 0), 0, Math.max(0, n - 1)), true);
        // histograms grow incrementally
        const [x0, x1, y0, y1] = ch.T.box;
        for (; hist.done < ch.samples.length; hist.done++) { const p = ch.samples[hist.done], i = Math.floor((p[0] - x0) / (x1 - x0) * NB), j = Math.floor((p[1] - y0) / (y1 - y0) * NB); if (i >= 0 && i < NB) hist.x[i]++; if (j >= 0 && j < NB) hist.y[j]++; }
        const ns = ch.samples.length;
        if (ns > 20 && (essC.n < 0 || ns - essC.n > Math.max(40, 0.04 * ns))) { const S = ch.samples.slice(-20000); essC = { n: ns, v: [0, 1].map(d => A.ess(S.map(q => q[d]), 800)), m: S.length }; }
        met.set(ch.prop ? Math.round(100 * ch.acc / ch.prop) + '%' : '–', essC.n > 0 ? `${Math.round(essC.v[0])} · ${Math.round(essC.v[1])}` : '–', String(ns));
        save(); draw();
        if (runner.playing()) { refreshSoon(); renderSoon(); } else { insp.refresh(); renderMx(); }
      }
      function fieldImg(v, C) {
        const T0 = ch.T, [x0, x1, y0, y1] = T0.box, pw = v.X(x1) - v.X(x0), ph = v.Y(y0) - v.Y(y1);
        const W = Math.max(2, Math.ceil(pw / 3)), H = Math.max(2, Math.ceil(ph / 3)), key = [s.target, W, H, C.surface, C.purple].join();
        if (!field || field.key !== key) {
          const lp = []; let mx = -Infinity;
          for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) { const val = T0.logp([x0 + (x1 - x0) * (i + 0.5) / W, y1 - (y1 - y0) * (j + 0.5) / H]); lp.push(val); if (val > mx) mx = val; }
          const off = document.createElement('canvas'); off.width = W; off.height = H;
          const oc = off.getContext('2d'), img = oc.createImageData(W, H);
          lp.forEach((val, k) => { const c = PG.rgb(PG.seq(Math.pow(Math.exp(val - mx), 0.5) * 0.85, C)); img.data[4 * k] = c[0]; img.data[4 * k + 1] = c[1]; img.data[4 * k + 2] = c[2]; img.data[4 * k + 3] = 255; });
          oc.putImageData(img, 0, 0);
          field = { key, off, W, H };
        }
        return { off: field.off, W, H, px0: v.X(x0), py0: v.Y(y1), pw, ph };
      }
      const geom = (w, h) => { const MR = 66, MB = 58; return { v: PG.view({ x0: ch.T.box[0], x1: ch.T.box[1], y0: ch.T.box[2], y1: ch.T.box[3] }, w - MR, h - MB, { equal: true, pad: 8 }), MR, MB }; };
      // o.und: not decided yet (drawn in ink, no ×); o.stage: in the Storyteller, how far the replay has come (index in SEQ)
      function drawProposal(ctx, v, rec, C, bold, o) {
        o = o || {}; const und = !!o.und, stage = o.stage == null ? 9 : o.stage;
        const a = [v.X(rec.x[0]), v.Y(rec.x[1])], b = [v.X(rec.xp[0]), v.Y(rec.xp[1])], col = und ? C.ink : rec.acc ? C.teal : C.rose, lw = bold ? 2.6 : 1.3;
        ctx.globalAlpha = bold ? 1 : 0.55;
        if (rec.kind === 'hmc' && rec.traj) {
          if (stage >= 2) { ctx.beginPath(); rec.traj.forEach((q, k) => { const px = v.X(q[0]), py = v.Y(q[1]); k ? ctx.lineTo(px, py) : ctx.moveTo(px, py); }); ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.stroke(); }
          if (bold && stage >= 2) rec.traj.forEach(q => { ctx.beginPath(); ctx.arc(v.X(q[0]), v.Y(q[1]), 2.2, 0, 7); ctx.fillStyle = col; ctx.fill(); });
          if (bold && stage >= 1) PG.arrow(ctx, a[0], a[1], a[0] + v.sx * 0.45 * rec.p0[0], a[1] - v.sy * 0.45 * rec.p0[1], { color: C.gold, lw: 2.2, head: 8 });
        } else {
          if (bold && stage >= 1 && rec.kind === 'mala') { PG.arrow(ctx, a[0], a[1], v.X(rec.mu[0]), v.Y(rec.mu[1]), { color: C.gold, lw: 2, head: 7 }); ctx.beginPath(); ctx.arc(v.X(rec.mu[0]), v.Y(rec.mu[1]), ch.o.epsM * v.sx, 0, 7); ctx.setLineDash([4, 3]); ctx.strokeStyle = C.gold; ctx.lineWidth = 1.2; ctx.stroke(); ctx.setLineDash([]); }
          if (bold && stage >= 1 && rec.kind === 'mh') { ctx.beginPath(); ctx.arc(a[0], a[1], ch.o.sigma * v.sx, 0, 7); ctx.setLineDash([4, 3]); ctx.strokeStyle = C.gold; ctx.lineWidth = 1.2; ctx.stroke(); ctx.setLineDash([]); }
          if (bold && stage >= 1 && rec.kind === 'gibbs') {   // the conditional density along the moving coordinate
            const i = rec.coord, sdv = rec.csd, pts = [];
            for (let k = -40; k <= 40; k++) { const u = rec.cmean + sdv * 3.2 * k / 40, dens = Math.exp(-0.5 * ((u - rec.cmean) / sdv) ** 2), q = i === 0 ? [u, rec.x[1]] : [rec.x[0], u]; pts.push([v.X(q[0]) - (i === 1 ? 26 * dens : 0), v.Y(q[1]) - (i === 0 ? 26 * dens : 0)]); }
            ctx.beginPath(); pts.forEach((q, k) => (k ? ctx.lineTo(q[0], q[1]) : ctx.moveTo(q[0], q[1]))); ctx.strokeStyle = C.gold; ctx.lineWidth = 1.8; ctx.stroke();
          }
          if (stage >= 2) PG.arrow(ctx, a[0], a[1], b[0], b[1], { color: col, lw, head: bold ? 9 : 6 });
        }
        if (!rec.acc && !und && stage >= 2) { ctx.strokeStyle = C.rose; ctx.lineWidth = bold ? 2.6 : 1.5; const r = bold ? 6 : 4; ctx.beginPath(); ctx.moveTo(b[0] - r, b[1] - r); ctx.lineTo(b[0] + r, b[1] + r); ctx.moveTo(b[0] + r, b[1] - r); ctx.lineTo(b[0] - r, b[1] + r); ctx.stroke(); }
        ctx.globalAlpha = 1;
      }
      function draw() {
        if (!ch) return;
        const C = PG.col();
        if (main.visible()) {
          const { ctx, w, h } = main.fit(), { v } = geom(w, h); main.v = v;
          ctx.fillStyle = C.surface; ctx.fillRect(0, 0, w, h);
          const f = fieldImg(v, C); ctx.save(); ctx.imageSmoothingEnabled = true; ctx.drawImage(f.off, 0, 0, f.W, f.H, f.px0, f.py0, f.pw, f.ph); ctx.restore();
          ctx.strokeStyle = C.line; ctx.lineWidth = 1; ctx.strokeRect(f.px0, f.py0, f.pw, f.ph);
          const S = ch.samples, from = Math.max(0, S.length - 3000);
          ctx.fillStyle = PG.rgba(C.ink, 0.38); for (let k = from; k < S.length; k++) { ctx.beginPath(); ctx.arc(v.X(S[k][0]), v.Y(S[k][1]), 1.7, 0, 7); ctx.fill(); }
          ctx.beginPath(); for (let k = Math.max(0, S.length - 30); k < S.length; k++) { const px = v.X(S[k][0]), py = v.Y(S[k][1]); k > S.length - 30 && k > 0 ? ctx.lineTo(px, py) : ctx.moveTo(px, py); } ctx.strokeStyle = PG.rgba(C.blue, 0.75); ctx.lineWidth = 1.3; ctx.stroke();
          ensurePend();
          if (pendOn() && X4.pend) {   // the proposal being replayed or guessed (earlier ones faint)
            const nr = ch.recs.length - (X4.done ? 1 : 0); for (let k = Math.max(0, nr - 6); k < nr; k++) drawProposal(ctx, v, ch.recs[k], C, false);
            drawProposal(ctx, v, X4.pend, C, true, { und: !X4.done, stage: st.mx === 'story' ? X4.rev : 9 });
          } else {
            const selT2 = s.follow ? (ch.recs.length ? ch.recs[ch.recs.length - 1].t : -1) : s.scrub, sr = recAt(selT2);
            if (sr) { const i0 = sr.t - ch.recs[0].t; for (let k = Math.max(0, i0 - 6); k < i0; k++) drawProposal(ctx, v, ch.recs[k], C, false); drawProposal(ctx, v, sr, C, true); }
          }
          const sr0 = !pendOn() && !s.follow ? recAt(s.scrub) : null, cxp = sr0 ? sr0.state : ch.x; ctx.beginPath(); ctx.arc(v.X(cxp[0]), v.Y(cxp[1]), 7, 0, 7); ctx.strokeStyle = C.ink; ctx.lineWidth = 2.4; ctx.stroke();
          // marginal histograms (bars) against the true marginals (lines)
          const [x0, x1, y0, y1] = ch.T.box, tot = Math.max(1, hist.done), bx = (x1 - x0) / NB, by = (y1 - y0) / NB;
          const hb = v.Y(y0) + 6, hh = h - hb - 6, mxx = Math.max(...marg[0].d, ...Array.from(hist.x, c => c / tot / bx)) || 1;
          for (let i = 0; i < NB; i++) { const d = hist.x[i] / tot / bx, ph = hh * d / mxx; ctx.fillStyle = PG.rgba(C.blue, 0.55); ctx.fillRect(v.X(x0 + i * bx), hb, v.X(x0 + bx) - v.X(x0) - 0.8, ph); }
          ctx.beginPath(); marg[0].d.forEach((d, i) => { const px = v.X(x0 + (i + 0.5) * bx), py = hb + hh * d / mxx; i ? ctx.lineTo(px, py) : ctx.moveTo(px, py); }); ctx.strokeStyle = C.purple; ctx.lineWidth = 2; ctx.stroke();
          const rb = v.X(x1) + 6, rw = w - rb - 6, mxy = Math.max(...marg[1].d, ...Array.from(hist.y, c => c / tot / by)) || 1;
          for (let j = 0; j < NB; j++) { const d = hist.y[j] / tot / by, pw = rw * d / mxy; ctx.fillStyle = PG.rgba(C.blue, 0.55); ctx.fillRect(rb, v.Y(y0 + (j + 1) * by), pw, v.Y(y0) - v.Y(y0 + by) - 0.8); }
          ctx.beginPath(); marg[1].d.forEach((d, j) => { const py = v.Y(y0 + (j + 0.5) * by), px = rb + rw * d / mxy; j ? ctx.lineTo(px, py) : ctx.moveTo(px, py); }); ctx.strokeStyle = C.purple; ctx.lineWidth = 2; ctx.stroke();
          PG.text(ctx, `${A.SAMPLERS[s.sampler]} on "${ch.T.name}"`, f.px0 + 8, f.py0 + 13, { C, size: 12, bold: true, halo: true });
          PG.text(ctx, pendOn() && X4.pend && !X4.done ? 'plain arrow: the proposal, not decided yet · bars: samples · purple: true marginal' : 'green arrow: accepted · red ×: rejected · bars: samples · purple: true marginal', f.px0 + 8, f.py0 + 29, { C, size: 10.5, halo: true, color: C.ink2 });
        }
        if (tr.visible()) {
          const { ctx, w, h } = tr.fit(); ctx.fillStyle = C.surface; ctx.fillRect(0, 0, w, h);
          const S = ch.samples, N = S.length, from = Math.max(0, N - 1500), [x0, x1, y0, y1] = ch.T.box, half = (h - 20) / 2;
          tr.geo = { from, N, w };
          [[0, x0, x1, 'x₁'], [1, y0, y1, 'x₂']].forEach(([d, lo, hi, lab], k) => {
            const top = 16 + k * half, Yp = val => top + half - 4 - (half - 8) * (val - lo) / (hi - lo), Xp = t => 34 + (w - 44) * (t - from) / Math.max(1, N - 1 - from);
            ctx.strokeStyle = C.line; ctx.strokeRect(34, top, w - 44, half - 2);
            ctx.beginPath(); for (let t = from; t < N; t++) { const px = Xp(t), py = Yp(S[t][d]); t > from ? ctx.lineTo(px, py) : ctx.moveTo(px, py); } ctx.strokeStyle = k ? C.teal : C.blue; ctx.lineWidth = 1.2; ctx.stroke();
            PG.text(ctx, lab, 6, top + half / 2, { C, size: 12, bold: true, color: k ? C.teal : C.blue });
            const sr = !s.follow ? recAt(s.scrub) : null; if (sr && sr.n >= from) { ctx.strokeStyle = C.ink; ctx.lineWidth = 1.4; ctx.beginPath(); ctx.moveTo(Xp(sr.n), top); ctx.lineTo(Xp(sr.n), top + half - 2); ctx.stroke(); }
          });
          PG.text(ctx, `Trace of the last ${Math.min(N, 1500)} samples · a good chain looks like noise, a sticky one like steps · click to scrub`, 10, 8, { C, size: 10.5, bold: true, color: C.ink2 });
        }
      }
      listen(main, {
        click: p => { const v = main.v; if (!v) return; const x = [v.ix(p.x), v.iy(p.y)], b = ch.T.box; if (x[0] < b[0] || x[0] > b[1] || x[1] < b[2] || x[1] > b[3]) return; s.start = x; newChain(); },
        hover: p => { const v = main.v; if (!v) return; const x = [v.ix(p.x), v.iy(p.y)], b = ch.T.box; main.el.style.cursor = 'crosshair'; if (mxOn()) return; insp.hover(x[0] >= b[0] && x[0] <= b[1] && x[1] >= b[2] && x[1] <= b[3] ? { kind: 'xy', id: x.map(a => a.toFixed(2)).join(), x } : null); },
        leave: () => insp.hover(null)
      });
      listen(tr, { click: p => { const g = tr.geo; if (!g || !ch.recs.length) return; const t = Math.round(g.from + (p.x - 34) / (g.w - 44) * Math.max(1, g.N - 1 - g.from)); const rec = ch.recs.slice().reverse().find(r => r.n <= t) || ch.recs[0]; runner.stop(); s.follow = false; chkF.set(false, true); s.scrub = rec.t; insp.pin({ kind: 'rec', id: rec.t }); after(); } });
      newChain();
      // back from another topic: the same chain and its samples
      if (RS && RS.ch && RS.params.tg === s.target && RS.params.sm === s.sampler) { ch = RS.ch; hist = RS.hist; }
      const SDESC = {
        mh: { body: 'Random-walk Metropolis–Hastings proposes x′ = x + σ·z with z standard normal (dashed circle: one σ), then accepts with probability A. The proposal is symmetric, so the q terms cancel. Too small a σ crawls (high acceptance, small steps); too large a σ is rejected almost always. Around 25–45% acceptance is a good target in two dimensions.', tex: 'A=\\min\\Big(1,\\frac{\\pi(x\')\\,q(x\\mid x\')}{\\pi(x)\\,q(x\'\\mid x)}\\Big)=\\min\\Big(1,\\frac{\\pi(x\')}{\\pi(x)}\\Big)' },
        gibbs: { body: 'Gibbs sampling updates one coordinate at a time, drawing it from its exact conditional distribution given the other (the gold bell curve). Every move is accepted, but on a strongly correlated target the axis-aligned moves are short, so the chain mixes slowly. One sample is recorded after each full sweep (both coordinates).', tex: 'x_1\\sim p(x_1\\mid x_2)=\\mathcal N(\\rho x_2,\\ s^2(1-\\rho^2))' },
        hmc: { body: 'Hamiltonian Monte Carlo (HMC) gives the point a random momentum p (gold arrow) and lets it glide over the landscape −log π for L leapfrog steps of size ε (the trajectory), then accepts with the change in total energy H. Long, curved moves that are still accepted: far less random-walk behavior. Too large an ε makes H blow up (divergence), most often in the neck of the funnel.', tex: ['H(x,p)=-\\log\\pi(x)+\\tfrac12\\lVert p\\rVert^2,\\qquad A=\\min\\big(1,\\ e^{-(H_1-H_0)}\\big)', 'p\\leftarrow p+\\tfrac\\varepsilon2\\nabla\\log\\pi(x),\\ \\ x\\leftarrow x+\\varepsilon p,\\ \\ p\\leftarrow p+\\tfrac\\varepsilon2\\nabla\\log\\pi(x)'] },
        mala: { body: 'The Metropolis-adjusted Langevin algorithm (MALA) moves along the gradient first (gold arrow to μ), then adds noise of size ε (dashed circle). The proposal is not symmetric, so the acceptance ratio keeps both q terms.', tex: ['x\'=x+\\tfrac{\\varepsilon^2}{2}\\nabla\\log\\pi(x)+\\varepsilon z', 'A=\\min\\Big(1,\\frac{\\pi(x\')\\,q(x\\mid x\')}{\\pi(x)\\,q(x\'\\mid x)}\\Big)'] }
      };
      function recCard(rec, C) {
        const e = x => `(${T.n(x[0], 2)},\\ ${T.n(x[1], 2)})`, Av = Math.min(1, Math.exp(rec.logA)), dec = rec.acc ? 'accepted' : 'rejected';
        const out = { kicker: `Proposal #${rec.t + 1} · ${dec}`, title: rec.kind === 'gibbs' ? `x${rec.coord === 0 ? '₁' : '₂'} drawn from its conditional` : `A = ${F(Av, 4)}, u = ${F(rec.u, 4)}`, color: rec.acc ? C.teal : C.rose, rows: [] };
        const ud = rec.u == null ? '' : `<p>A uniform number u = ${F(rec.u, 4)} was drawn: ${rec.u < Av ? 'u < A, so the move was <b>accepted</b>' : 'u ≥ A, so the move was <b>rejected</b> and the chain stayed put (the current point is counted again)'}.</p>`;
        out.rows.push(['from x', `(${F(rec.x[0], 3)}, ${F(rec.x[1], 3)})`], ['to x′', `(${F(rec.xp[0], 3)}, ${F(rec.xp[1], 3)})`], ['log π(x) · log π(x′)', `${F(rec.lp, 3)} · ${F(rec.lpp, 3)}`]);
        if (rec.kind === 'mh') Object.assign(out, { body: '<p>The proposal is symmetric, so A only compares the target densities.</p>' + ud, tex: [`A=\\min\\Big(1,\\frac{\\pi(x\')}{\\pi(x)}\\Big)=\\min\\big(1,\\ e^{${T.n(rec.lpp, 3)}-(${T.n(rec.lp, 3)})}\\big)=\\min(1,\\ ${T.n(Math.exp(rec.logA), 4)})=${T.n(Av, 4)}`] });
        if (rec.kind === 'mala') { out.tex = [`\\log q(x'\\mid x)=-\\frac{\\lVert x'-x-\\tfrac{\\varepsilon^2}{2}\\nabla\\log\\pi(x)\\rVert^2}{2\\varepsilon^2}=${T.n(rec.lqf, 3)},\\quad \\log q(x\\mid x')=${T.n(rec.lqr, 3)}`, `\\log\\frac{\\pi(x')q(x\\mid x')}{\\pi(x)q(x'\\mid x)}=${T.n(rec.lpp, 3)}-(${T.n(rec.lp, 3)})+(${T.n(rec.lqr, 3)})-(${T.n(rec.lqf, 3)})=${T.n(rec.logA, 3)}`, `A=\\min(1,\\ e^{${T.n(rec.logA, 3)}})=${T.n(Av, 4)}`]; out.body = '<p>The gradient drift makes going forward and coming back unequally likely, so the q terms do not cancel (they are written up to the same constant, which cancels).</p>' + ud; out.rows.push(['∇log π(x)', `(${F(rec.g[0], 3)}, ${F(rec.g[1], 3)})`]); }
        if (rec.kind === 'hmc') { out.title = `ΔH = ${F(rec.dH, 4)}, A = ${F(Av, 4)}`; out.tex = [`H_0=-\\log\\pi(x)+\\tfrac12\\lVert p_0\\rVert^2=${T.n(-rec.lp, 3)}+${T.n(0.5 * (rec.p0[0] ** 2 + rec.p0[1] ** 2), 3)}=${T.n(rec.H0, 4)}`, isFinite(rec.H1) ? `H_1=-\\log\\pi(x')+\\tfrac12\\lVert p_L\\rVert^2=${T.n(-rec.lpp, 3)}+${T.n(0.5 * (rec.p1[0] ** 2 + rec.p1[1] ** 2), 3)}=${T.n(rec.H1, 4)}` : 'H_1=\\infty', `A=\\min\\big(1,\\ e^{-(H_1-H_0)}\\big)=\\min\\big(1,\\ e^{${T.n(-rec.dH, 4)}}\\big)=${T.n(Av, 4)}`];
          out.body = `<p>${ch.o.L} leapfrog steps of size ε = ${F(ch.o.eps, 3)} from momentum p₀ = (${F(rec.p0[0], 2)}, ${F(rec.p0[1], 2)}). Exact Hamiltonian dynamics would keep H constant; the leapfrog error ΔH is what decides acceptance.${rec.diverged ? ' <b>Divergence:</b> the energy blew up, so the step size is too large for this region.' : ''}</p>` + ud; out.rows.push(['ΔH = H₁ − H₀', F(rec.dH, 5)], ['trajectory points', String(rec.traj.length)]); }
        if (rec.kind === 'gibbs') { const i = rec.coord; out.body = `<p>Coordinate x${i ? '₂' : '₁'} was redrawn from its exact conditional given x${i ? '₁' : '₂'} = ${F(rec.x[1 - i], 3)}. The acceptance ratio is exactly 1, so Gibbs never rejects.</p>`; out.tex = [`x_${i + 1}\\sim\\mathcal N\\big(\\rho\\,x_${2 - i},\\ s^2(1-\\rho^2)\\big)=\\mathcal N(${T.n(rec.cmean, 3)},\\ ${T.n(rec.csd, 3)}^2)`, `\\text{drawn: } x_${i + 1}=${T.n(rec.xp[i], 3)},\\quad A=1`]; }
        return out;
      }
      /* ---------- explain modes: one proposal as a block diagram, and the log acceptance ratio that adds up ---------- */
      const pt = p => `(${F(p[0], 2)}, ${F(p[1], 2)})`;
      const kin = p => 0.5 * (p[0] * p[0] + p[1] * p[1]);
      const AofR = rec => (rec.coord != null ? 1 : Math.min(1, Math.exp(rec.logA)));
      // the proposal the panel shows: Detective, the latest (or the one scrubbed to); otherwise the pending one
      const mxRec = () => (pendOn() ? X4.pend : s.follow ? (ch.recs.length ? ch.recs[ch.recs.length - 1] : null) : recAt(s.scrub));
      const mHid = () => st.mx === 'guess' && !X4.done;
      function mcDiagram(rec, dim) {
        const D = PG.dg({ sel: selBox(), dim }), w = 140, XX = [8, 172, 336, 500], y1 = 30, y2 = 116, hh = 50, g = rec.coord != null, k = rec.kind, Av = AofR(rec), i = rec.coord;
        const b1 = g ? [`x${i ? '₂' : '₁'} given x${i ? '₁' : '₂'}`, `N(${F(rec.cmean, 2)}, ${F(rec.csd, 2)}²)`] : k === 'mh' ? ['noise z ~ N(0, I)', `step sd σ = ${F(ch.o.sigma, 3)}`] : k === 'mala' ? ['drift along ∇log π', `to ${pt(rec.mu)}`] : ['momentum p₀ ~ N(0, I)', `½‖p₀‖² = ${F(kin(rec.p0), 3)}`];
        const pr = g ? [`draw x${i ? '₂' : '₁'}`, pt(rec.xp)] : k === 'hmc' ? [`${ch.o.L} leapfrog steps`, `to ${pt(rec.xp)}`] : [k === 'mh' ? 'x′ = x + σz' : 'x′ = drift + εz', pt(rec.xp)];
        const b3 = k === 'mala' && !g ? ['log q both ways', `${F(rec.lqr, 2)} · ${F(rec.lqf, 2)}`] : k === 'hmc' && !g ? ['energy H₁ at x′', `${F(rec.H1, 3)} (H₀ ${F(rec.H0, 3)})`] : ['log π(x′)', F(rec.lpp, 3)];
        let h = D.lab(8, 18, 'make a proposal', 'h', 'start') + D.lab(632, 104, 'accept or reject it', 'h', 'end');
        for (const yy of [y1, y2]) for (let c = 0; c < 3; c++) h += D.edge(XX[c] + w, yy + 25, XX[c + 1], yy + 25, true);
        h += `<path class="pg-e lit" d="M${XX[3] + w / 2} ${y1 + hh} V${y1 + hh + 12} H${XX[0] + w / 2} V${y2}"/>`;
        h += D.node('cur', XX[0], y1, w, hh, 'slate', `x = ${pt(rec.x)}`, `log π(x) = ${F(rec.lp, 3)}`)
          + D.node('b1', XX[1], y1, w, hh, 'gold', b1[0], b1[1]) + D.node('prop', XX[2], y1, w, hh, 'blue', pr[0], pr[1]) + D.node('b3', XX[3], y1, w, hh, 'purple', b3[0], b3[1])
          + D.node('ratio', XX[0], y2, w, hh, 'gold', g ? 'log r = 0' : 'log r = Σ terms', g ? 'exact conditional' : F(rec.logA, 3))
          + D.node('acc', XX[1], y2, w, hh, 'purple', 'A = min(1, r)', F(Av, 4))
          + D.node('u', XX[2], y2, w, hh, 'slate', g ? 'no u needed' : 'u ~ U(0, 1): u < A?', g ? 'A = 1' : `u = ${F(rec.u, 3)} ${rec.u < Av ? '<' : '≥'} A`)
          + D.node('dec', XX[3], y2, w, hh, rec.acc ? 'teal' : 'rose', rec.acc ? 'accepted' : 'rejected', rec.acc ? 'x moves to x′' : 'x stays, counted again');
        h += D.lab(8, 186, `${A.SAMPLERS[s.sampler]} · proposal #${rec.t + 1}`, 's', 'start');
        return D.svg(194, h, 'One proposal of the sampler as a block diagram');
      }
      function mcSums(rec) {
        const terms = A.acceptTerms(rec).map(([lb, v], j) => [v, lb.replace(/\s/g, ''), ['blue', 'slate', 'teal', 'orange'][j], 'mterm']);
        const Av = AofR(rec), g = rec.coord != null;
        return colSvg(terms, [g ? 0 : rec.logA, 'log r', 'gold', 'ratio'], 'The log acceptance ratio adds up', g ? 'Gibbs draws from the exact conditional: the ratio is exactly 1 (log r = 0), so every move is accepted' : `the ${terms.length} terms add up to log r = ${F(rec.logA, 3)}, so A = min(1, e^log r) = ${F(Av, 4)}`);
      }
      const STAGE = rec => {
        const g = rec.coord != null, k = rec.kind, Av = AofR(rec);
        return [`The chain is at x = ${pt(rec.x)}, where log π(x) = ${F(rec.lp, 3)}.`,
          g ? `Coordinate x${rec.coord ? '₂' : '₁'} is redrawn from its exact conditional given the other: N(${F(rec.cmean, 3)}, ${F(rec.csd, 3)}²).` : k === 'mh' ? `Draw a random step z from a standard normal; the step size is σ = ${F(ch.o.sigma, 3)} (dashed circle).` : k === 'mala' ? `Follow the gradient first: the drift x + ε²/2 ∇log π(x) lands at ${pt(rec.mu)} (gold arrow).` : `Draw a random momentum p₀ = ${pt(rec.p0)} (gold arrow), kinetic energy ½‖p₀‖² = ${F(kin(rec.p0), 3)}.`,
          g ? `The draw gives x′ = ${pt(rec.xp)}.` : k === 'hmc' ? `${ch.o.L} leapfrog steps of size ε = ${F(ch.o.eps, 3)} glide to x′ = ${pt(rec.xp)}.` : `The proposal is x′ = ${pt(rec.xp)}.`,
          k === 'mala' && !g ? `The proposal is not symmetric: log q(x | x′) = ${F(rec.lqr, 3)} and log q(x′ | x) = ${F(rec.lqf, 3)}.` : k === 'hmc' && !g ? `Total energy before: H₀ = ${F(rec.H0, 3)}; after: H₁ = ${F(rec.H1, 3)} (ΔH = ${F(rec.dH, 3)}).` : `log π(x′) = ${F(rec.lpp, 3)}: the target is ${rec.lpp > rec.lp ? 'higher' : 'lower'} there than at x.`,
          g ? 'For Gibbs the ratio is exactly 1: log r = 0.' : `The terms add up to the log ratio: log r = ${F(rec.logA, 3)}.`,
          g ? 'A = 1: an exact conditional draw is always accepted.' : `A = min(1, e^log r) = ${F(Av, 4)}.`,
          g ? 'No uniform number is needed.' : `Draw u = ${F(rec.u, 3)} from Uniform(0, 1): u ${rec.u < Av ? '<' : '≥'} A.`,
          rec.acc ? 'So the move is <b>accepted</b>: the chain moves to x′.' : 'So the move is <b>rejected</b>: the chain stays at x, and x is counted again as a sample.'];
      };
      function mcPanel() {
        const sc = scoreOf();
        if (st.mx === 'detective') {
          const rec = mxRec();
          if (!rec) return '<p class="by-cap">Press Step or Play in the rail to make the first proposal.</p>';
          return head(`One proposal · <b>${A.SAMPLERS[s.sampler]}</b>`, 'click any box') + mcDiagram(rec) + mcSums(rec);
        }
        ensurePend(); const rec = X4.pend; if (!rec) return '';
        if (st.mx === 'story') {
          const dim = new Set(SEQ.slice(X4.rev + 1));
          return bar2(false, `proposal #${rec.t + 1} · stage ${X4.rev + 1} of ${SEQ.length}`) + `<p class="by-cap">${STAGE(rec)[X4.rev]}</p>` + head(`One proposal · <b>${A.SAMPLERS[s.sampler]}</b>`, 'click any box') + mcDiagram(rec, dim) + mcSums(rec);
        }
        if (rec.coord != null) return '<p class="by-cap">Gibbs sampling accepts every draw: each one comes from the exact conditional distribution, so the acceptance ratio is always 1. Switch the sampler to Metropolis–Hastings, Langevin or Hamiltonian to play.</p>' + mcDiagram(rec) + mcSums(rec);
        const Av = AofR(rec);
        const answer = ok => verdict(ok, X4.res ? `${ok ? 'Right' : 'Not this time'}: A = ${F(Av, 3)} and u = ${F(rec.u, 3)}, so it was <b>${rec.acc ? 'accepted' : 'rejected'}</b>. Score ${sc[0]} of ${sc[1]}. <button type="button" class="btn primary" data-act="next">Next proposal</button>` : 'Not this time: A = 0.000 and u = 0.000, so it was accepted. Score 0 of 0. <button type="button" class="btn">Next proposal</button>') + head('Why', 'click any box') + mcDiagram(rec) + mcSums(rec);
        if (X4.done) return answer(X4.res ? X4.res.ok : null);
        const card = PG.guessCard({ question: 'Guess first: accepted or rejected?', options: [['acc', 'Accepted', 'teal'], ['rej', 'Rejected', 'rose']], score: sc })
          .replace('</p>', `</p><p class="by-gx">From x = ${pt(rec.x)} the sampler proposes x′ = ${pt(rec.xp)} (the plain arrow). The uniform draw is <b>u = ${F(rec.u, 3)}</b>: the move is accepted when u < A = min(1, π(x′)/π(x)${rec.kind === 'mala' ? ' × the q ratio' : rec.kind === 'hmc' ? ' × the change in kinetic energy' : ''}). Brighter color means higher density.</p>`);
        return guessWrap(answer(false), card);
      }
      function mcCard(id) {
        if (mHid()) return null;
        const rec = mxRec(); if (!rec) return null;
        const C = PG.col(), full = recCard(rec, C), g = rec.coord != null, Av = AofR(rec), terms = A.acceptTerms(rec), d = SDESC[s.sampler];
        const K = { kicker: `Proposal #${rec.t + 1} · ${A.SAMPLERS[s.sampler]}` };
        if (id === 'cur') { const gr = ch.T.grad(rec.x); return Object.assign(K, { title: `x = ${pt(rec.x)}`, color: C.slate, body: '<p>The current state of the chain. The sampler only needs log π up to a constant: differences of log π decide acceptance, and Langevin and Hamiltonian moves also use its gradient.</p>', rows: [['log π(x) (unnormalized)', F(rec.lp, 4)], ['∇ log π(x)', pt(gr)]] }); }
        if (id === 'b1' || id === 'prop') return Object.assign(K, { title: id === 'b1' ? 'The random part' : `x′ = ${pt(rec.xp)}`, color: id === 'b1' ? C.gold : C.blue, body: `<p>${d.body}</p>`, tex: d.tex, rows: full.rows });
        if (id === 'b3' || id === 'ratio' || id === 'mterm') return Object.assign(K, { title: g ? 'log r = 0' : `log r = ${F(rec.logA, 4)}`, color: C.gold, body: g ? '<p>A draw from the exact conditional needs no correction: the ratio is 1.</p>' : '<p>The log of the acceptance ratio is a sum of terms: the change in log density, plus (Langevin) the log ratio of the two proposal densities, or (Hamiltonian) the change in kinetic energy. The columns in the panel are these terms.</p>',
          tex: g ? [] : [`\\log r=${terms.map(t => `(${T.n(t[1], 3)})`).join('+')}=${T.n(rec.logA, 4)}`], rows: terms.map(t => [t[0], F(t[1], 4)]) });
        if (id === 'acc' || id === 'u' || id === 'dec') return Object.assign(full, { kicker: K.kicker });
        return null;
      }
      function mcAct(a) {
        const show = quick => { if (quick) return; if (st.mx === 'story') insp.pin({ kind: 'box', id: SEQ[X4.rev] }); draw(); renderMx(); insp.refresh(); };
        if (a === 'next') { if (X4.pend && !X4.done) return; newPend(); show(); return; }
        // one stage forward; after the decision, the next proposal
        const fwd = () => { ensurePend(); if (X4.rev >= SEQ.length - 1) { newPend(); return; } X4.rev++; if (X4.rev === SEQ.length - 1) commitPend(); };
        if (a === 'play') {
          if (storyT) { stopStory(); renderMx(); return; }
          runner.stop();
          playStory(quick => { fwd(); show(quick); return quick ? X4.rev < SEQ.length - 1 : true; }); return;
        }
        stopStory();
        if (a === 'fwd') fwd();
        if (a === 'back') X4.rev = Math.max(0, X4.rev - 1);
        if (a === 'reset') X4.rev = 0;
        show();
      }
      return {
        panel: mcPanel, card: mcCard, act: mcAct,
        guess(v) { const rec = X4.pend; if (!rec || X4.done || st.mx !== 'guess' || rec.coord != null) return; const ok = (v === 'acc') === rec.acc, sc = scoreOf(); sc[1]++; if (ok) sc[0]++; st.guess = v; X4.res = { ok }; commitPend(); insp.refresh(); },
        mxIdle() {
          if (mHid()) return { kicker: 'Guess first', title: 'Make your guess', body: '<p>The Inspector opens after you guess. Read the proposal and u in the panel, then choose accepted or rejected.</p>' };
          const rec = mxRec(); if (!rec) return { kicker: A.SAMPLERS[s.sampler], title: 'No proposal yet', body: '<p>Press Step or Play in the rail to make the first proposal.</p>' };
          const c = st.mx === 'story' ? mcCard(SEQ[X4.rev]) || recCard(rec, PG.col()) : recCard(rec, PG.col()); c.foot = 'Click any box or column in the panel to see its math.'; return c;
        },
        box(id) { if (mHid()) return; stopStory(); if (st.mx === 'story') { const k = SEQ.indexOf(id); if (k >= 0) { X4.rev = Math.max(X4.rev, k); if (X4.rev === SEQ.length - 1) commitPend(); } } insp.toggle({ kind: 'box', id }); draw(); renderMx(); },
        onMx() {
          const p = pendOn(); runner.el.parentNode.hidden = p; gScrub.hidden = p; if (p) runner.stop();
          X4.pend = null; X4.done = false; X4.rev = 0; X4.res = null;
          if (p) { s.follow = true; s.scrub = -1; chkF.set(true, true); ensurePend(); }
          if (st.mx === 'detective' && ch && !ch.recs.length) { ch.step(); after(); }
        },
        draw, params: () => ({ tg: s.target, sm: s.sampler, sig: s.sigma, eps: s.eps, L: s.L, epsM: s.epsM }),
        destroy() { runner.stop(); }, snap: () => ({ ch, hist }),
        idle() {
          const C = PG.col(), d = SDESC[s.sampler], last = ch && ch.recs.length ? ch.recs[ch.recs.length - 1] : null;
          const rows = [['proposals · accepted', ch ? `${ch.prop} · ${ch.acc}` : '–'], ['effective sample size x₁ · x₂', essC.n > 0 ? `${F(essC.v[0], 0)} · ${F(essC.v[1], 0)} of ${essC.m}` : 'needs more samples']];
          if (last && !runner.playing()) rows.push(['latest: ' + (last.acc ? 'accepted' : 'rejected'), last.kind === 'gibbs' ? 'A = 1' : `A = ${F(Math.min(1, Math.exp(last.logA)), 3)}`]);
          return { kicker: A.SAMPLERS[s.sampler], title: 'How it moves', color: C.teal, body: `<p>Markov chain Monte Carlo (MCMC) draws samples from a density π(x) known only up to a constant, by a random walk whose long-run distribution is π. ${d.body}</p><p>The effective sample size (ESS) counts how many independent draws the correlated chain is worth (from its autocorrelation). Scrub to any proposal, or click the trace, to see why it was accepted.</p>`, tex: d.tex, rows,
            mini: ch && ch.samples.length > 30 ? (ctx, w, h) => { const S = ch.samples.slice(-4000), ac = [0, 1].map(dd => A.autocorr(S.map(q => q[dd]), 60)); ctx.strokeStyle = C.line; ctx.beginPath(); ctx.moveTo(10, h / 2 + 10); ctx.lineTo(w - 10, h / 2 + 10); ctx.stroke(); ac.forEach((a, k) => { ctx.beginPath(); a.forEach((r, t) => { const px = 10 + (w - 20) * t / 60, py = h / 2 + 10 - (h / 2 - 18) * r; t ? ctx.lineTo(px, py) : ctx.moveTo(px, py); }); ctx.strokeStyle = k ? C.teal : C.blue; ctx.lineWidth = 2; ctx.stroke(); }); PG.text(ctx, 'autocorrelation of x₁ (blue) and x₂ (teal), lags 0–60', 8, 9, { C, size: 10, color: C.ink2 }); } : null };
        },
        explain(sel) {
          const C = PG.col();
          if (sel.kind === 'rec') { const rec = recAt(sel.id); return rec ? recCard(rec, C) : null; }
          if (sel.kind === 'xy') { const lp = ch.T.logp(sel.x), g = ch.T.grad(sel.x); return { kicker: `The point (${F(sel.x[0], 2)}, ${F(sel.x[1], 2)})`, title: `log π(x) = ${F(lp, 3)}`, color: C.purple, body: '<p>The sampler only ever needs π up to a constant: differences of log π decide acceptance, and HMC and Langevin also use the gradient. Click to restart the chain here.</p>', rows: [['log π(x) (unnormalized)', F(lp, 4)], ['∇ log π(x)', `(${F(g[0], 3)}, ${F(g[1], 3)})`]] }; }
          return null;
        }
      };
    }

    mount();
    const offR = PG.onResize(L.stage, () => cur && cur.draw()), offT = PG.onTheme(() => cur && cur.draw());
    api.about(`<h2>How to use this lab</h2>
<p>Three topics (chosen in the rail) share one Inspector: hover anything for the numbers behind it, click to pin, Esc to clear.</p>
<ul><li><b>Updating.</b> A coin with a Beta prior, or an unknown mean with a Normal prior and known noise. Add observations one at a time (or play a stream drawn from a true value you choose) and watch prior × likelihood become the posterior. The lower plot traces the posterior mean and its credible interval as data arrive; click a step to see the update it made.</li>
<li><b>Your data.</b> In Updating, type or paste your own observations under "Your data": a run of coin flips (H and T, or 1 and 0) or a list of numbers. They replace the data, in order, and are read in your browser only; nothing is uploaded or saved in the link.</li>
<li><b>Explain modes.</b> The tabs above the lab pick a mode for any topic; "Classic" is the lab as described here. <i>Detective</i> draws Bayes' rule as a block diagram with this update's numbers (prior × likelihood ÷ evidence = posterior, at a point you click), the counts or precisions that add up to the posterior, and the evidence as a sum of one log term per observation; for a Gaussian process, the posterior at a place x* (the kernel matrix, the weights of each observation, the mean as a weighted sum of the y values, and the variance as prior minus explained); for MCMC, one proposal from start to accept or reject, with the log acceptance ratio as a sum of terms. <i>Storyteller</i> replays the computation: one observation at a time (yesterday's posterior is today's prior), or one stage of a proposal at a time. <i>Guess first</i> asks before it shows: where the posterior mean lands after a batch of new data, what the GP mean is at x*, or whether a proposal is accepted given its uniform draw u. Click any box or column for its math in the Inspector.</li>
<li><b>Gaussian process.</b> A Gaussian process (GP) is a prior over whole functions. Click "+ Add" to place observations, drag them, pick a kernel and tune its hyperparameters, or press "Fit by marginal likelihood" and watch the red dot climb the map in the lower right. Hover the plot: the kernel row \\(k(x,\\cdot)\\) appears at the bottom and the same row lights up in the heat map.</li>
<li><b>MCMC sampling.</b> Markov chain Monte Carlo (MCMC) explores a density by a random walk. Pick a target and a sampler, press Play, and watch proposals (green accepted, red rejected), the histograms filling toward the true marginals (purple) and the trace plots. Pause and drag the "Proposal" slider to any past move: the Inspector shows its acceptance ratio with the numbers used. Click the plane to restart from there.</li></ul>
<h2>Things to try</h2>
<ul><li>Coin, prior Beta(20, 20), true chance 0.9, Play stream: how many flips until the posterior mean passes 0.8? Repeat with Beta(1, 1). What does a strong prior cost, and what does it buy with little data?</li>
<li>Mean, prior sd τ₀ = 0.2 centered at −2, true mean 2: watch the weight on the prior mean (Inspector) fall as n grows. Why does the posterior predictive (orange) never get narrower than σ?</li>
<li>Gaussian process, "Two clusters with a gap", radial basis function (RBF) kernel: drag ℓ from 0.05 to 2. Where does the band widen, and what happens to the sampled functions in the gap? Then press "Fit by marginal likelihood".</li>
<li>"Trend plus season" with the RBF kernel, then with "Linear + periodic" and a fit: which extrapolates past x = 1 sensibly?</li>
<li>MCMC, two modes, Metropolis–Hastings with σ = 0.3, then σ = 3: which one visits both modes, and what are the acceptance rates? Compare the effective sample size (ESS).</li>
<li>Correlated Gaussian: Gibbs against Hamiltonian Monte Carlo (ε = 0.25, L = 15) for 2,000 samples. Which has the larger ESS, and why do Gibbs's moves zigzag?</li>
<li>Funnel with Hamiltonian Monte Carlo, ε = 0.8: scrub to a rejected proposal deep in the neck and read ΔH. Then lower ε.</li></ul>
<p>Every formula is computed from scratch for this page and checked against SciPy (Beta, Normal and beta-binomial distributions) and scikit-learn's GaussianProcessRegressor (posterior mean, variance, log marginal likelihood and its gradient); the samplers are checked for correct acceptance ratios, energy conservation and reversibility of the leapfrog steps, and recovery of a known Gaussian.</p>`);
    return { destroy() { stopStory(); clearTimeout(mxT); if (cur) cur.destroy(); offs.forEach(f => f()); offR(); offT(); insp.destroy(); modeBar.destroy(); cancelAnimationFrame(dsoon); clearTimeout(saveT); clearTimeout(refT); } };
  });
})();
