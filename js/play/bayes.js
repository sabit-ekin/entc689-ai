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

  PG.register('bayes', function (body, api) {
    const P = api.params;
    const st = { mode: ['update', 'gp', 'mcmc'].includes(P.mode) ? P.mode : 'update', seed: num(P.seed, 1) };
    const L = PG.layout(body);
    if (!document.getElementById('by-style')) {
      const s = document.createElement('style'); s.id = 'by-style';
      s.textContent = '.by-rail{display:flex;flex-direction:column;gap:.75em}'
        + '.pg-stage.by-rows{grid-template-rows:minmax(0,1.7fr) minmax(0,1fr)}'
        + '.pg-stage.by-gp{grid-template-columns:minmax(0,1.65fr) minmax(0,1fr);grid-template-rows:minmax(0,1fr) minmax(0,1fr)}.pg-stage.by-gp .by-main{grid-row:1/3}'
        + '.by-sw{font:700 1em var(--ui);color:var(--c);white-space:nowrap}'
        + '@media (max-width:760px){.pg-stage.by-rows,.pg-stage.by-gp{grid-template-columns:minmax(0,1fr);grid-template-rows:auto}.pg-stage.by-gp .by-main{grid-row:auto}.pg-stage .pg-cv.by-small{min-height:60vw}}';
      document.head.appendChild(s);
    }
    const gMode = PG.ui.group(L.rail, 'Mode');
    PG.ui.seg(gMode, { value: st.mode, options: [['update', 'Updating'], ['gp', 'Gaussian process'], ['mcmc', 'MCMC sampling']], onChange: v => { st.mode = v; mount(); } });
    const railBox = PG.el(L.rail, 'div', 'by-rail');
    let cur = null, offs = [], Q = {}, mountedOnce = false;
    const insp = PG.inspector(L.insp, {
      idle: () => (cur ? cur.idle() : null),
      explain: sel => (cur ? cur.explain(sel) : null),
      onPin: () => cur && cur.draw()
    });
    // link updates are coalesced: browsers limit how often the address can change
    let saveT = 0, lastSaved = '';
    function save() { clearTimeout(saveT); saveT = setTimeout(() => { if (!cur) return; const o = Object.assign({ mode: st.mode, seed: st.seed }, cur.params()), k = JSON.stringify(o); if (k !== lastSaved) { lastSaved = k; api.save(o); } }, 350); }
    function mount() {
      if (cur) cur.destroy();
      cur = null;
      offs.forEach(f => f()); offs = [];
      railBox.innerHTML = ''; L.stage.innerHTML = ''; L.stage.className = 'pg-stage';
      insp.pin(null); insp.hover(null);
      Q = !mountedOnce && (P.mode || 'update') === st.mode ? P : {}; mountedOnce = true;
      cur = (st.mode === 'gp' ? mountGP : st.mode === 'mcmc' ? mountMCMC : mountUpdate)();
      save(); cur.draw(); insp.refresh();
    }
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
      const post = (k) => (s.model === 'coin' ? A.coinPosterior(s.a, s.b, data.slice(0, k == null ? data.length : k), s.level) : A.normalPosterior(s.mu0, s.tau0, s.sig, data.slice(0, k == null ? data.length : k), s.level));
      function rebuildHist() { hist = []; for (let t = 0; t <= data.length; t++) hist.push(post(t)); }
      function add(v) { if (data.length >= MAXN) return false; data.push(v); hist.push(post()); refresh(); return true; }
      function refresh() { save(); metrics(); draw(); if (runner && runner.playing()) refreshSoon(); else insp.refresh(); }
      const g0 = PG.ui.group(railBox, 'Model');
      PG.ui.seg(g0, { value: s.model, options: [['coin', 'Coin (Beta–Binomial)'], ['normal', 'Mean (Normal–Normal)']], onChange: v => { s.model = v; data = []; rebuildHist(); controls(); insp.pin(null); refresh(); } });
      const gP = PG.ui.group(railBox, 'Prior'), gD = PG.ui.group(railBox, 'Data');
      const met = PG.ui.metrics(railBox, ['Observations', 'Posterior mean', 'Interval width']);
      const runner = PG.runner(railBox, { playLabel: 'Play stream', stepLabel: 'One more', speeds: [['Slow', 0.12], ['Fast', 0.5], ['Faster', 3]], speed: 0,
        step: () => add(s.model === 'coin' ? (r() < s.p ? 1 : 0) : s.mu + s.sig * r.normal()), reset: () => { data = []; r = M.rng(st.seed * 101 + 7); rebuildHist(); insp.pin(null); refresh(); },
        draw: () => {}, done: () => insp.refresh(), toEnd: () => { for (let i = 0; i < 100; i++) if (!add(s.model === 'coin' ? (r() < s.p ? 1 : 0) : s.mu + s.sig * r.normal())) break; }, visible: () => main.visible() });
      PG.ui.note(railBox, 'The stream draws observations from the true value you set; the model does not know it.');
      function controls() {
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
      function curves(n) {
        const [lo, hi] = range(), xs = Array.from({ length: n }, (_, i) => lo + (hi - lo) * i / (n - 1)), q = hist[hist.length - 1];
        if (s.model === 'coin') {
          const xx = xs.map(x => M.clamp(x, 1e-4, 1 - 1e-4));
          return { xs, q, prior: xx.map(x => A.betaPdf(x, s.a, s.b)), lik: q.n ? xx.map(x => A.betaPdf(x, q.heads + 1, q.tails + 1)) : null, post: xx.map(x => A.betaPdf(x, q.a, q.b)), pred: null };
        }
        return { xs, q, prior: xs.map(x => A.normPdf(x, s.mu0, s.tau0)), lik: q.n ? xs.map(x => A.normPdf(x, q.xbar, s.sig / Math.sqrt(q.n))) : null, post: xs.map(x => A.normPdf(x, q.mu, q.tau)), pred: xs.map(x => A.normPdf(x, q.pred.mean, q.pred.sd)) };
      }
      function draw() {
        const C = PG.col();
        if (main.visible()) {
          const { ctx, w, h } = main.fit(), cv = curves(301), q = cv.q;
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
          const sel = insp.active();
          if (sel && sel.kind === 'p') { const px = v.X(sel.x); ctx.strokeStyle = C.ink; ctx.lineWidth = 1.2; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(px, 10); ctx.lineTo(px, v.Y(0)); ctx.stroke(); ctx.setLineDash([]); }
          // legend
          const leg = [[C.slate, 'prior'], [C.green, 'likelihood (scaled)'], [C.purple, `posterior, ${Math.round(s.level * 100)}% interval shaded`]].concat(cv.pred ? [[C.orange, 'predictive for the next x']] : []);
          leg.forEach(([c, t], i) => PG.text(ctx, '— ' + t, w - 10, 14 + 15 * i, { C, size: 11, align: 'right', halo: true, bold: true, color: c }));
          // the observation strip
          const y0 = h - STRIP + 6; ctx.fillStyle = C.sunk; ctx.fillRect(0, y0, w, STRIP - 6);
          if (s.model === 'coin') {
            const show = data.slice(-36), off = data.length - show.length, bw = Math.min(22, (w - 20) / 36);
            show.forEach((f, i) => { const cx = 12 + i * bw + bw / 2, cy = y0 + (STRIP - 6) / 2, idx = off + i; ctx.beginPath(); ctx.arc(cx, cy, bw * 0.4, 0, 7); ctx.fillStyle = f ? C.teal : C.orange; ctx.fill(); if (sel && sel.kind === 'step' && sel.id === idx + 1) { ctx.strokeStyle = C.ink; ctx.lineWidth = 2; ctx.stroke(); } PG.text(ctx, f ? 'H' : 'T', cx, cy + 0.5, { C, size: 10, bold: true, align: 'center', color: C.surface }); });
            if (!data.length) PG.text(ctx, 'Flips appear here: press + Heads, + Tails or Play stream', w / 2, y0 + (STRIP - 6) / 2, { C, size: 11.5, align: 'center', color: C.ink2 });
            main.strip = { y0, bw, off };
          } else {
            data.forEach((x, i) => { const px = v.X(M.clamp(x, lo, hi)); ctx.beginPath(); ctx.moveTo(px, y0 + 6); ctx.lineTo(px, h - 6); ctx.strokeStyle = sel && sel.kind === 'step' && sel.id === i + 1 ? C.ink : PG.rgba(C.blue, 0.7); ctx.lineWidth = sel && sel.kind === 'step' && sel.id === i + 1 ? 3 : 2; ctx.stroke(); });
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
            const i = Math.floor((p.x - 12) / main.strip.bw) + main.strip.off; if (i >= 0 && i < data.length) { insp.toggle({ kind: 'step', id: i + 1 }); draw(); }
            return;
          }
          const [lo, hi] = range(); insp.toggle({ kind: 'p', id: 'p', x: M.clamp(v.ix(p.x), lo, hi) }); draw();
        },
        hover: p => { const v = main.v; if (!v) return; const h = main.el.getBoundingClientRect().height; if (p.y > h - STRIP) { main.el.style.cursor = s.model === 'normal' ? 'copy' : 'pointer'; return; } main.el.style.cursor = 'crosshair'; const [lo, hi] = range(); insp.hover({ kind: 'p', id: 'h' + Math.round(v.ix(p.x) * 400), x: M.clamp(v.ix(p.x), lo, hi) }); if (!insp.pinned) drawSoon(); },
        leave: () => { insp.hover(null); drawSoon(); }
      });
      listen(tl, { click: p => { const v = tl.v; if (!v) return; const t = Math.round(M.clamp(v.ix(p.x), 0, data.length)); insp.toggle({ kind: 'step', id: t }); draw(); },
        hover: p => { const v = tl.v; if (!v) return; insp.hover({ kind: 'step', id: Math.round(M.clamp(v.ix(p.x), 0, data.length)) }); if (!insp.pinned) drawSoon(); }, leave: () => { insp.hover(null); drawSoon(); } });
      rebuildHist(); metrics();
      main.el.addEventListener('keydown', e => { if (s.model !== 'coin') return; if (e.key === 'h' || e.key === 'H') add(1); if (e.key === 't' || e.key === 'T') add(0); });
      function postTex(q) { return s.model === 'coin' ? `\\mathrm{Beta}(a+h,\\ b+t)=\\mathrm{Beta}(${T.n(s.a, 1)}+${q.heads},\\ ${T.n(s.b, 1)}+${q.tails})=\\mathrm{Beta}(${T.n(q.a, 1)},\\ ${T.n(q.b, 1)})` : `\\frac{1}{\\tau_n^2}=\\frac{1}{\\tau_0^2}+\\frac{n}{\\sigma^2}=${T.n(1 / s.tau0 ** 2, 3)}+\\frac{${q.n}}{${T.n(s.sig ** 2, 3)}}=${T.n(q.prec, 3)},\\quad \\mu_n=\\tau_n^2\\Big(\\frac{\\mu_0}{\\tau_0^2}+\\frac{\\sum x_i}{\\sigma^2}\\Big)=${T.n(q.mu, 3)}`; }
      function rowsOf(q) {
        const lv = Math.round(s.level * 100) + '% interval';
        return s.model === 'coin' ? [['heads · tails', `${q.heads} · ${q.tails}`], ['posterior mean a′/(a′+b′)', F(q.mean, 4)], ['MAP (a′−1)/(a′+b′−2)', q.map == null ? 'none (a′ or b′ ≤ 1)' : F(q.map, 4)], ['MLE h/n', q.mle == null ? 'none (no data)' : F(q.mle, 4)], [lv, `[${F(q.ci[0], 3)}, ${F(q.ci[1], 3)}]`], ['P(next flip is heads)', F(q.predHeads, 4)]]
          : [['n · sample mean x̄', `${q.n} · ${q.xbar == null ? '–' : F(q.xbar, 3)}`], ['posterior mean μₙ (= MAP)', F(q.mu, 4)], ['posterior sd τₙ', F(q.tau, 4)], ['MLE x̄', q.mle == null ? 'none (no data)' : F(q.mle, 4)], [lv, `[${F(q.ci[0], 3)}, ${F(q.ci[1], 3)}]`], ['weight on the prior mean', F(q.weightPrior, 3)], ['next x ~ N(μₙ, τₙ² + σ²)', `sd ${F(q.pred.sd, 3)}`]];
      }
      return {
        draw, params: () => (s.model === 'coin' ? { um: 'coin', a: s.a, b: s.b, p: s.p, lv: s.level } : { um: 'normal', mu0: s.mu0, tau0: s.tau0, nsd: s.sig, mu: s.mu, lv: s.level }),
        destroy() { runner.stop(); },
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
      const hm = PG.canvas(L.stage, { label: 'Covariance heat map: k(x, x′) or the posterior covariance on a grid', cls: 'by-small' });
      const lm = PG.canvas(L.stage, { label: 'Log marginal likelihood over two hyperparameters, with the path of the fit', cls: 'by-small' });
      function makeZ() { const r = M.rng(1000 + s.zseed); Z = Array.from({ length: 5 }, () => GRID.map(() => r.normal())); }
      function load() { const D = A.gpData(s.preset, st.seed); X = D.X; Y = D.y; ver++; stopFit(); trail = []; insp.pin(null); refit(true); }
      function refit(landToo) {
        try { model = A.gpFit(X, Y, s.kind, s.th); err = ''; } catch (e) { model = null; err = 'The kernel matrix is not positive definite here: raise the noise.'; }
        if (model) { post = A.gpGridPosterior(model, GRID); sample(); heat(); }
        if (landToo) { clearTimeout(landT); landT = setTimeout(() => { landscape(); draw(); }, fitting ? 600 : 120); }
        metrics(); save(); draw(); insp.refresh();
      }
      function sample() { samples = model && post ? A.gpSamples(post, Z.slice(0, s.ns)) : []; }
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
          if (model && post) {
            const sd = post.S.map((r, i) => Math.sqrt(Math.max(0, r[i])));
            ctx.beginPath(); GRID.forEach((g, i) => ctx.lineTo(v.X(g), Math.max(-40, v.Y(post.mean[i] + 1.96 * sd[i])))); for (let i = GRID.length - 1; i >= 0; i--) ctx.lineTo(v.X(GRID[i]), Math.min(h + 40, v.Y(post.mean[i] - 1.96 * sd[i]))); ctx.closePath(); ctx.fillStyle = PG.rgba(C.blue, 0.16); ctx.fill();
            const sc = [C.teal, C.gold, C.rose, C.green, C.orange];
            samples.forEach((f, k) => curve(ctx, v, GRID, f, PG.rgba(sc[k % 5], 0.9), 1.5));
            curve(ctx, v, GRID, post.mean, C.blue, 3);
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
          const sp = sel && sel.kind === 'obs' ? sel.id : -1;
          X.forEach((x, i) => { ctx.beginPath(); ctx.arc(v.X(x), v.Y(Y[i]), 5, 0, 7); ctx.fillStyle = C.ink; ctx.fill(); ctx.strokeStyle = C.surface; ctx.lineWidth = 1.5; ctx.stroke(); if (i === sp || i === dragI) { ctx.beginPath(); ctx.arc(v.X(x), v.Y(Y[i]), 10, 0, 7); ctx.strokeStyle = C.ink; ctx.lineWidth = 2; ctx.stroke(); } });
          PG.text(ctx, `${A.KERNELS[s.kind]} kernel · mean μ(x) (blue), 95% band, ${s.ns} sampled function${s.ns === 1 ? '' : 's'}`, 10, 14, { C, size: 12, bold: true, halo: true, color: C.ink });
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
        up: () => { if (dragI >= 0) { const i = dragI; dragI = -1; refit(true); insp.pin({ kind: 'obs', id: i }); } },
        click: p => {
          const v = main.v; if (!v) return; const x = M.clamp(v.ix(p.x), -1.05, 1.05), y = M.clamp(v.iy(p.y), -2.9, 2.9);
          if (s.click === 'add') { X.push(x); Y.push(y); ver++; stopFit(); refit(true); }
          else if (s.click === 'erase') { const i = near(p, 14); if (i >= 0) { X.splice(i, 1); Y.splice(i, 1); ver++; insp.pin(null); stopFit(); refit(true); } }
          else { const i = near(p); insp.toggle(i >= 0 ? { kind: 'obs', id: i } : { kind: 'x', id: x.toFixed(3), x }); draw(); }
        },
        hover: p => { const v = main.v; if (!v) return; if (s.click !== 'inspect') { main.el.style.cursor = s.click === 'add' ? 'copy' : 'pointer'; return; } const i = near(p); main.el.style.cursor = i >= 0 ? 'grab' : 'crosshair'; insp.hover(i >= 0 ? { kind: 'obs', id: i } : { kind: 'x', id: v.ix(p.x).toFixed(2), x: M.clamp(v.ix(p.x), -1.1, 1.1) }); if (!insp.pinned) drawSoon(); },
        leave: () => { insp.hover(null); drawSoon(); }
      });
      function near(p, rad) { const v = main.v; if (!v) return -1; let b = -1, bd = rad || 10; X.forEach((x, i) => { const d = Math.hypot(v.X(x) - p.x, v.Y(Y[i]) - p.y); if (d < bd) { bd = d; b = i; } }); return b; }
      const cellAt = p => { const g = hm.geo; if (!g) return null; const i = Math.floor((p.y - g.oy) / g.cs), j = Math.floor((p.x - g.ox) / g.cs); return i >= 0 && j >= 0 && i < g.n && j < g.n ? { kind: 'cell', id: i + ',' + j, i, j } : null; };
      listen(hm, { hover: p => { insp.hover(cellAt(p)); if (!insp.pinned) drawSoon(); }, click: p => { const c = cellAt(p); if (c) { insp.toggle(c); draw(); } }, leave: () => { insp.hover(null); drawSoon(); } });
      const landAt = p => { const v = lm.v; if (!v || !land) return null; const a = v.ix(p.x), b = v.iy(p.y); if (a < land.la[0] || a > land.la[1] || b < land.lb[0] || b > land.lb[1]) return null; return { kind: 'lml', id: a.toFixed(2) + ',' + b.toFixed(2), a: Math.pow(10, a), b: Math.pow(10, b) }; };
      listen(lm, { hover: p => insp.hover(landAt(p)), leave: () => insp.hover(null),
        click: p => { const q = landAt(p); if (!q) return; stopFit(); s.th[land.pa] = +q.a.toPrecision(3); s.th[land.pb] = +q.b.toPrecision(3); [land.pa, land.pb].forEach(k => ctl[k] && ctl[k].set(s.th[k], true)); trail = []; refit(true); } });
      makeZ(); load();
      function kernelTex() {
        const t = s.th, n = (v) => T.n(v, 3);
        const lin = `${n(t.bias)}^2+${n(t.slope)}^2\\,x x'`, per = `${n(t.amp)}^2\\exp\\!\\Big(-\\frac{2\\sin^2(\\pi|x-x'|/${n(t.period)})}{${n(t.ell)}^2}\\Big)`;
        return { rbf: `k(x,x')=${n(t.amp)}^2\\exp\\!\\Big(-\\frac{(x-x')^2}{2\\cdot ${n(t.ell)}^2}\\Big)`, matern: `k(x,x')=${n(t.amp)}^2\\Big(1+\\frac{\\sqrt3\\,|x-x'|}{${n(t.ell)}}\\Big)e^{-\\sqrt3|x-x'|/${n(t.ell)}}`, periodic: `k(x,x')=${per}`, linear: `k(x,x')=${lin}`, sum: `k(x,x')=${lin}+${per}` }[s.kind];
      }
      const KDESC = { rbf: 'The radial basis function (RBF) kernel makes very smooth functions; ℓ sets how far apart two inputs can be and still move together.', matern: 'The Matérn 3/2 kernel makes rougher functions (once differentiable), closer to many real signals.', periodic: 'The periodic kernel repeats with period p: inputs a whole period apart are perfectly correlated.', linear: 'The linear kernel gives straight lines: Bayesian linear regression with an offset and a slope.', sum: 'Adding kernels adds functions: a straight trend plus a repeating season.' };
      return {
        draw, params: () => Object.assign({ gd: s.preset, k: s.kind, ns: s.ns, heat: s.heat }, ...A.KPARAMS[s.kind].concat(['noise']).map(p => ({ [p === 'period' ? 'per' : p]: s.th[p] }))),
        destroy() { stopFit(); clearTimeout(landT); },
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
      const g1 = PG.ui.group(railBox, 'Target and sampler');
      const selT = PG.ui.select(g1, { label: 'Target density π(x)', value: s.target, options: Object.entries(A.TARGETS).map(([k, t]) => [k, t.name]), onChange: v => { s.target = v; if (s.sampler === 'gibbs' && v !== 'gauss') { s.sampler = 'mh'; segS.set('mh', true); samplerControls(); gnote.textContent = 'Gibbs sampling needs the conditional distributions, which this lab has only for the correlated Gaussian, so the sampler switched to Metropolis–Hastings.'; } else gnote.textContent = ''; s.start = null; field = null; newChain(); } });
      const segS = PG.ui.seg(g1, { label: 'Sampler', value: s.sampler, options: [['mh', 'Metropolis–Hastings'], ['gibbs', 'Gibbs'], ['hmc', 'Hamiltonian'], ['mala', 'Langevin']], onChange: v => { s.sampler = v; if (v === 'gibbs' && s.target !== 'gauss') { s.target = 'gauss'; selT.set('gauss', true); field = null; s.start = null; gnote.textContent = 'Gibbs sampling switched the target to the correlated Gaussian: it needs the conditional distributions.'; } else gnote.textContent = ''; samplerControls(); newChain(); } });
      const gnote = PG.ui.note(g1, '');
      const gS = PG.el(g1, 'div', 'by-rail');
      const runner = PG.runner(railBox, { speeds: [['Slow', 0.06], ['Medium', 0.4], ['Fast', 8], ['Fastest', 80]], speed: 0,
        step: () => { ch.step(); return ch.samples.length < 150000; }, reset: () => newChain(), draw: () => after(), done: () => insp.refresh(), toEnd: () => { for (let i = 0; i < 3000; i++) ch.step(); }, visible: () => main.visible() });
      const gScrub = PG.ui.group(railBox, 'Scrub through the proposals');
      const scrub = PG.ui.slider(gScrub, { label: 'Proposal', min: 0, max: 1, value: 0, fmt: v => (ch && ch.recs.length ? '#' + (ch.recs[0].t + v + 1) : '–'), onInput: v => { if (!ch || !ch.recs.length) return; runner.stop(); s.follow = false; chkF.set(false, true); s.scrub = ch.recs[0].t + v; insp.pin({ kind: 'rec', id: s.scrub }); draw(); } });
      const chkF = PG.ui.check(gScrub, { label: 'Follow the latest proposal', value: true, onChange: v => { s.follow = v; if (v) { s.scrub = -1; insp.pin(null); } after(); } });
      PG.ui.buttons(gScrub, [{ label: 'New random seed', onClick: () => { st.seed++; newChain(); } }]);
      PG.ui.note(gScrub, 'Click the plane to restart the chain from that point.');
      const met = PG.ui.metrics(railBox, ['Acceptance', 'ESS x₁ · x₂', 'Samples']);
      function samplerControls() {
        gS.innerHTML = '';
        const sl = (key, o) => PG.ui.slider(gS, Object.assign({ value: s[key], onInput: v => { s[key] = v; if (ch) { ch.o.sigma = s.sigma; ch.o.eps = s.eps; ch.o.L = s.L; ch.o.epsM = s.epsM; } save(); draw(); insp.refresh(); } }, o));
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
        if (runner.playing()) refreshSoon(); else insp.refresh();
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
      function drawProposal(ctx, v, rec, C, bold) {
        const a = [v.X(rec.x[0]), v.Y(rec.x[1])], b = [v.X(rec.xp[0]), v.Y(rec.xp[1])], col = rec.acc ? C.teal : C.rose, lw = bold ? 2.6 : 1.3;
        ctx.globalAlpha = bold ? 1 : 0.55;
        if (rec.kind === 'hmc' && rec.traj) {
          ctx.beginPath(); rec.traj.forEach((q, k) => { const px = v.X(q[0]), py = v.Y(q[1]); k ? ctx.lineTo(px, py) : ctx.moveTo(px, py); }); ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.stroke();
          if (bold) { rec.traj.forEach(q => { ctx.beginPath(); ctx.arc(v.X(q[0]), v.Y(q[1]), 2.2, 0, 7); ctx.fillStyle = col; ctx.fill(); }); PG.arrow(ctx, a[0], a[1], a[0] + v.sx * 0.45 * rec.p0[0], a[1] - v.sy * 0.45 * rec.p0[1], { color: C.gold, lw: 2.2, head: 8 }); }
        } else {
          if (bold && rec.kind === 'mala') { PG.arrow(ctx, a[0], a[1], v.X(rec.mu[0]), v.Y(rec.mu[1]), { color: C.gold, lw: 2, head: 7 }); ctx.beginPath(); ctx.arc(v.X(rec.mu[0]), v.Y(rec.mu[1]), ch.o.epsM * v.sx, 0, 7); ctx.setLineDash([4, 3]); ctx.strokeStyle = C.gold; ctx.lineWidth = 1.2; ctx.stroke(); ctx.setLineDash([]); }
          if (bold && rec.kind === 'mh') { ctx.beginPath(); ctx.arc(a[0], a[1], ch.o.sigma * v.sx, 0, 7); ctx.setLineDash([4, 3]); ctx.strokeStyle = C.gold; ctx.lineWidth = 1.2; ctx.stroke(); ctx.setLineDash([]); }
          if (bold && rec.kind === 'gibbs') {   // the conditional density along the moving coordinate
            const i = rec.coord, sdv = rec.csd, pts = [];
            for (let k = -40; k <= 40; k++) { const u = rec.cmean + sdv * 3.2 * k / 40, dens = Math.exp(-0.5 * ((u - rec.cmean) / sdv) ** 2), q = i === 0 ? [u, rec.x[1]] : [rec.x[0], u]; pts.push([v.X(q[0]) - (i === 1 ? 26 * dens : 0), v.Y(q[1]) - (i === 0 ? 26 * dens : 0)]); }
            ctx.beginPath(); pts.forEach((q, k) => (k ? ctx.lineTo(q[0], q[1]) : ctx.moveTo(q[0], q[1]))); ctx.strokeStyle = C.gold; ctx.lineWidth = 1.8; ctx.stroke();
          }
          PG.arrow(ctx, a[0], a[1], b[0], b[1], { color: col, lw, head: bold ? 9 : 6 });
        }
        if (!rec.acc) { ctx.strokeStyle = C.rose; ctx.lineWidth = bold ? 2.6 : 1.5; const r = bold ? 6 : 4; ctx.beginPath(); ctx.moveTo(b[0] - r, b[1] - r); ctx.lineTo(b[0] + r, b[1] + r); ctx.moveTo(b[0] + r, b[1] - r); ctx.lineTo(b[0] - r, b[1] + r); ctx.stroke(); }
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
          const selT2 = s.follow ? (ch.recs.length ? ch.recs[ch.recs.length - 1].t : -1) : s.scrub, sr = recAt(selT2);
          if (sr) { const i0 = sr.t - ch.recs[0].t; for (let k = Math.max(0, i0 - 6); k < i0; k++) drawProposal(ctx, v, ch.recs[k], C, false); drawProposal(ctx, v, sr, C, true); }
          const cxp = sr && !s.follow ? sr.state : ch.x; ctx.beginPath(); ctx.arc(v.X(cxp[0]), v.Y(cxp[1]), 7, 0, 7); ctx.strokeStyle = C.ink; ctx.lineWidth = 2.4; ctx.stroke();
          // marginal histograms (bars) against the true marginals (lines)
          const [x0, x1, y0, y1] = ch.T.box, tot = Math.max(1, hist.done), bx = (x1 - x0) / NB, by = (y1 - y0) / NB;
          const hb = v.Y(y0) + 6, hh = h - hb - 6, mxx = Math.max(...marg[0].d, ...Array.from(hist.x, c => c / tot / bx)) || 1;
          for (let i = 0; i < NB; i++) { const d = hist.x[i] / tot / bx, ph = hh * d / mxx; ctx.fillStyle = PG.rgba(C.blue, 0.55); ctx.fillRect(v.X(x0 + i * bx), hb, v.X(x0 + bx) - v.X(x0) - 0.8, ph); }
          ctx.beginPath(); marg[0].d.forEach((d, i) => { const px = v.X(x0 + (i + 0.5) * bx), py = hb + hh * d / mxx; i ? ctx.lineTo(px, py) : ctx.moveTo(px, py); }); ctx.strokeStyle = C.purple; ctx.lineWidth = 2; ctx.stroke();
          const rb = v.X(x1) + 6, rw = w - rb - 6, mxy = Math.max(...marg[1].d, ...Array.from(hist.y, c => c / tot / by)) || 1;
          for (let j = 0; j < NB; j++) { const d = hist.y[j] / tot / by, pw = rw * d / mxy; ctx.fillStyle = PG.rgba(C.blue, 0.55); ctx.fillRect(rb, v.Y(y0 + (j + 1) * by), pw, v.Y(y0) - v.Y(y0 + by) - 0.8); }
          ctx.beginPath(); marg[1].d.forEach((d, j) => { const py = v.Y(y0 + (j + 0.5) * by), px = rb + rw * d / mxy; j ? ctx.lineTo(px, py) : ctx.moveTo(px, py); }); ctx.strokeStyle = C.purple; ctx.lineWidth = 2; ctx.stroke();
          PG.text(ctx, `${A.SAMPLERS[s.sampler]} on "${ch.T.name}"`, f.px0 + 8, f.py0 + 13, { C, size: 12, bold: true, halo: true });
          PG.text(ctx, 'green arrow: accepted · red ×: rejected · bars: samples · purple: true marginal', f.px0 + 8, f.py0 + 29, { C, size: 10.5, halo: true, color: C.ink2 });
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
        hover: p => { const v = main.v; if (!v) return; const x = [v.ix(p.x), v.iy(p.y)], b = ch.T.box; main.el.style.cursor = 'crosshair'; insp.hover(x[0] >= b[0] && x[0] <= b[1] && x[1] >= b[2] && x[1] <= b[3] ? { kind: 'xy', id: x.map(a => a.toFixed(2)).join(), x } : null); },
        leave: () => insp.hover(null)
      });
      listen(tr, { click: p => { const g = tr.geo; if (!g || !ch.recs.length) return; const t = Math.round(g.from + (p.x - 34) / (g.w - 44) * Math.max(1, g.N - 1 - g.from)); const rec = ch.recs.slice().reverse().find(r => r.n <= t) || ch.recs[0]; runner.stop(); s.follow = false; chkF.set(false, true); s.scrub = rec.t; insp.pin({ kind: 'rec', id: rec.t }); after(); } });
      newChain();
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
      return {
        draw, params: () => ({ tg: s.target, sm: s.sampler, sig: s.sigma, eps: s.eps, L: s.L, epsM: s.epsM }),
        destroy() { runner.stop(); },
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
<p>Three modes share one Inspector: hover anything for the numbers behind it, click to pin, Esc to clear.</p>
<ul><li><b>Updating.</b> A coin with a Beta prior, or an unknown mean with a Normal prior and known noise. Add observations one at a time (or play a stream drawn from a true value you choose) and watch prior × likelihood become the posterior. The lower plot traces the posterior mean and its credible interval as data arrive; click a step to see the update it made.</li>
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
    return { destroy() { if (cur) cur.destroy(); offs.forEach(f => f()); offR(); offT(); insp.destroy(); cancelAnimationFrame(dsoon); clearTimeout(saveT); clearTimeout(refT); } };
  });
})();
