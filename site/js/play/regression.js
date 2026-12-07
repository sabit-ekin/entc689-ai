/* Regression lab (#play-regression): seven regression methods on 1-D points you can drag, add and erase.
   One model, two overlaid, or two side by side; a lower panel shows residuals, coefficient paths (drag λ),
   a bias–variance experiment, or error against complexity. The Inspector explains any point, any place on the
   x axis, any coefficient and any complexity setting from the fitted objects in regression-algo.js.
   Modes (the tab bar above the lab; link parameter mx): Classic is the lab above. Detective draws the method as a
   block diagram at the place ◆ and the prediction as a sum (A.parts); Step by step replays that diagram one box at a
   time; Showdown puts two methods on the same points, shades the gap between their curves and compares their errors;
   Guess first hides the answer until you guess ŷ at ◆ or the most influential point (A.influence).
   Your data: a table with a number to predict (PG.data, kind 'target'), when the catalog loads 'data'. */
(function () {
  'use strict';
  const M = window.PGM, A = window.PGA.regression, F = PG.fmt, esc = PG.esc;
  const T = Object.assign({}, PG.tex, { n: (x, d) => (x == null || Number.isNaN(x) ? '\\mathrm{n/a}' : PG.tex.n(x, d)) });
  const pn = (v, d) => (v < 0 ? `(${T.n(v, d)})` : T.n(v, d));   // a number in a formula, in parentheses when negative
  const BOX0 = { x0: -1.06, x1: 1.06, y0: -1.75, y1: 1.75 }, BOXE = { x0: -1.06, x1: 1.06, y0: -1.2, y1: 1.2 };
  const ORDER = ['ols', 'ridge', 'lasso', 'enet', 'huber', 'knn', 'tree'];
  const LIN = { ols: 1, ridge: 1, lasso: 1, enet: 1, huber: 1 }, PEN = { ridge: 1, lasso: 1, enet: 1 };
  const DEF = { method: 'ols', basis: 'poly', degree: 3, centers: 8, width: 0.25, lambda: 0.01, rho: 0.5, epsilon: 1.35, alpha: 1e-4, k: 5, weights: 'uniform', maxDepth: 3, minLeaf: 1 };
  const SEGS = { basis: 1, weights: 1, method: 1 };
  const relevant = h => ['method'].concat(LIN[h.method] ? ['basis'].concat(h.basis === 'rbf' ? ['centers', 'width'] : ['degree']) : [],
    PEN[h.method] ? ['lambda'] : [], h.method === 'enet' ? ['rho'] : [], h.method === 'huber' ? ['epsilon', 'alpha'] : [],
    h.method === 'knn' ? ['k', 'weights'] : [], h.method === 'tree' ? ['maxDepth', 'minLeaf'] : []);
  const logS = (lo, hi) => ({ min: Math.round(Math.log10(lo) * 20), max: Math.round(Math.log10(hi) * 20), map: v => +Math.pow(10, v / 20).toPrecision(2), unmap: v => Math.round(Math.log10(v) * 20) });
  const short = h => { const m = A.METHODS[h.method].name; if (!LIN[h.method]) return h.method === 'knn' ? `k-NN (k = ${h.k})` : `Tree (depth ${h.maxDepth})`; return m + (h.basis === 'rbf' ? `, ${h.centers} RBFs` : h.degree > 1 ? `, degree ${h.degree}` : ''); };
  const sup = s => String(s).replace(/\^(\d+)/g, (_, d) => [...d].map(c => '⁰¹²³⁴⁵⁶⁷⁸⁹'[+c]).join(''));
  // real tables for "Your data" (UCI Machine Learning Repository, CC BY 4.0; see tools/make_sample_data.py)
  const SAMPLES = [
    { id: 'iris', name: 'Iris flowers', file: 'data/samples/iris.csv', about: '150 flowers: petal width from petal length', spec: { label: 3, x: 2 },
      cite: 'Fisher, R. (1936). Iris. UCI Machine Learning Repository, <a href="https://doi.org/10.24432/C56C76" target="_blank" rel="noopener">doi:10.24432/C56C76</a>, CC BY 4.0; the copy bundled with scikit-learn, column names lightly edited.' },
    { id: 'wine', name: 'Wine chemistry', file: 'data/samples/wine.csv', about: '178 wines: flavanoids from total phenols', spec: { label: 6, x: 5 },
      cite: 'Aeberhard, S. and Forina, M. (1992). Wine. UCI Machine Learning Repository, <a href="https://doi.org/10.24432/C5PC7J" target="_blank" rel="noopener">doi:10.24432/C5PC7J</a>, CC BY 4.0; the copy bundled with scikit-learn, column names lightly edited.' },
    { id: 'cancer', name: 'Breast cancer cells', file: 'data/samples/breast-cancer.csv', about: '569 tumors: mean cell area from mean radius (a curve)', spec: { label: 3, x: 0 },
      cite: 'Wolberg, W., Mangasarian, O., Street, N. and Street, W. (1993). Breast Cancer Wisconsin (Diagnostic). UCI Machine Learning Repository, <a href="https://doi.org/10.24432/C5DW2B" target="_blank" rel="noopener">doi:10.24432/C5DW2B</a>, CC BY 4.0; the copy bundled with scikit-learn, column names lightly edited.' }
  ];
  // the modes: [key, tab label, one-line description shown at the top of the panel (and as the tab's tooltip)]
  const MIXES = [
    ['classic', 'Classic', ''],
    ['detective', 'Detective', 'The block diagram shows how the method turns x into ŷ at ◆, and the bars show the prediction adding up. Click or drag on the plot to move ◆; click any box or bar for its math.'],
    ['steps', 'Step by step', 'Press Replay and the prediction at ◆ is built one box at a time: in the diagram, in the bars and on the plot.'],
    ['showdown', 'Showdown', 'Two methods on the same points. Purple shading is the gap between their curves; the bars compare their errors. Choose the rival under Model B.'],
    ['guess', 'Guess first', 'The answer is hidden until you guess: where the fitted curve passes at ◆, or which point moves the fit the most.']
  ];
  const isExt = d => d === 'own' || SAMPLES.some(s => s.id === d);
  const findNode = (t, id) => (t.id === id ? t : t.left ? findNode(t.left, id) || findNode(t.right, id) : null);

  /* ---------- the explain views: pure functions of a fitted model, the place q and ctx { sel, dim, prefix } ---------- */
  const fitName = m => ({ ols: 'least squares', ridge: 'ridge', lasso: 'lasso', enet: 'elastic net', huber: 'Huber' }[m.method]);
  function diagram(m, q, ctx) {
    const { node, edge, lab, svg } = PG.dg({ sel: ctx.sel, dim: ctx.dim, prefix: ctx.prefix }), pp = A.parts(m, q), dim = id => (ctx.dim && ctx.dim.has(id) ? 'dim' : '');
    let h = '', H;
    if (m.kind === 'linear') {
      const R = pp.rows, top = 26, rh = 38, bh = 30, mid = top + (R * rh) / 2 - 24, yB = top + R * rh + 6, big = Math.max(1e-12, ...pp.items.map(t => Math.abs(t.v)));
      h += lab(47, 14, 'input', 'h') + lab(193, 14, 'feature φ → z', 'h') + lab(365, 14, '× weight β', 'h') + lab(505, 14, 'add', 'h') + lab(596, 14, 'output', 'h');
      pp.items.forEach((t, r) => {
        const y = top + r * rh, cy = y + bh / 2, lump = t.id === 'wo', off = !lump && t.beta === 0 ? 'dim' : '';
        h += edge(86, mid + 20, 118, cy, ctx.sel === (ctx.prefix || '') + t.id) + edge(268, cy, 300, cy) + edge(430, cy, 470, mid + 20, false, 1 + 3 * Math.abs(t.v) / big, t.v >= 0 ? 'teal' : 'rose');
        h += lump ? node('fo', 118, y, 150, bh, 'blue', `+ ${t.n} more features`, 'the smaller terms')
          : node('f' + t.j, 118, y, 150, bh, 'blue', `${sup(m.names[t.j])} = ${F(t.phi, 3)}`, `z = ${F(t.z, 2)}`, off);
        h += lump ? node('wo', 300, y, 130, bh, 'purple', `sum of ${t.n} terms`, `= ${F(t.v, 3)}`)
          : node(t.id, 300, y, 130, bh, 'purple', `× β = ${F(t.beta, 3)}`, `= ${F(t.v, 3)}`, off);
      });
      h += node('fit', 118, yB, 150, bh, 'gold', `fitted by ${fitName(m)}`, PEN[m.method] ? `λ = ${m.lambda.toPrecision(2)}` : m.method === 'huber' ? `ε = ${F(m.epsilon, 2)}, σ = ${F(m.sigma, 3)}` : 'sets β and b') + edge(268, yB + bh / 2, 300, yB + bh / 2);
      h += node('b', 300, yB, 130, bh, 'slate', 'intercept b', `= ${F(m.b0, 3)}`) + edge(430, yB + bh / 2, 470, mid + 20, false, 1.6, 'slate');
      h += node('in', 8, mid, 78, 40, 'slate', `x = ${F(q, 2)}`, '◆') + node('sum', 470, mid, 70, 40, 'gold', 'add up', F(pp.total, 3));
      h += edge(540, mid + 20, 556, mid + 20, true) + node('out', 556, mid, 80, 40, 'green', `ŷ = ${F(pp.total, 3)}`, 'prediction');
      H = yB + bh + 6;
    } else if (m.kind === 'knn') {
      const R = pp.rows, top = 26, rh = 38, bh = 30, mid = Math.max(top, top + (R * rh) / 2 - 24);
      h += lab(43, 14, 'input', 'h') + lab(156, 14, 'distances', 'h') + lab(331, 14, `the ${m.k} nearest`, 'h') + lab(496, 14, 'average', 'h') + lab(596, 14, 'output', 'h');
      pp.items.forEach((t, r) => {
        const y = top + r * rh, cy = y + bh / 2, lump = t.id === 'nbo';
        h += edge(216, mid + 20, 246, cy) + edge(416, cy, 448, mid + 20, false, 1 + 3 * (lump ? t.rest.reduce((s, u) => s + u.share, 0) : t.share), 'purple');
        h += lump ? node('nbo', 246, y, 170, bh, 'purple', `+ ${t.n} farther neighbors`, `together pull ${F(t.v, 3)}`)
          : node(t.id, 246, y, 170, bh, 'purple', `#${t.i} · y = ${F(t.y, 2)}`, `d = ${F(t.d, 3)} · share ${F(t.share, 2)}`);
      });
      h += node('in', 8, mid, 70, 40, 'slate', `x = ${F(q, 2)}`, '◆') + edge(78, mid + 20, 96, mid + 20) + node('dist', 96, mid, 120, 40, 'blue', 'distances', `to all ${m.n} points`);
      h += node('avg', 448, mid, 96, 40, 'gold', m.weights === 'distance' ? 'weighted avg' : 'average', `of k = ${m.k}`) + edge(544, mid + 20, 556, mid + 20, true) + node('out', 556, mid, 80, 40, 'green', `ŷ = ${F(pp.total, 3)}`, 'prediction');
      H = Math.max(top + R * rh, mid + 44) + 4;
    } else {
      const rh = 44, top = 24, path = pp.path;
      h += lab(43, 14, 'input', 'h') + lab(265, 14, 'the questions on the path', 'h') + lab(495, 14, 'the other side', 'h');
      h += node('in', 8, top, 70, 34, 'slate', `x = ${F(q, 2)}`, '◆') + edge(78, top + 17, 150, top + 17, true);
      path.forEach((nd, t) => {
        const y = top + t * rh;
        if (nd.left) {
          const go = q <= nd.threshold, next = go ? nd.left : nd.right, other = go ? nd.right : nd.left;
          h += node('n' + nd.id, 150, y, 230, 34, 'blue', `x ≤ ${F(nd.threshold, 3)}? ${go ? 'yes' : 'no'}`, `${nd.n} points · mean ${F(nd.value, 3)}`);
          h += edge(265, y + 34, 265, y + rh, true) + edge(380, y + 17, 420, y + 17);
          h += node('o' + other.id, 420, y + 2, 150, 30, 'slate', `${go ? 'no' : 'yes'} → ${other.n} points`, `mean ${F(other.value, 3)}`, 'rg-off ' + dim('n' + next.id));
        } else {
          h += node('n' + nd.id, 150, y, 230, 34, 'green', `leaf · ${nd.n} points`, `mean = ${F(nd.value, 3)}`);
          h += edge(380, y + 17, 420, y + 17, true) + node('out', 420, y, 150, 34, 'green', `ŷ = ${F(nd.value, 3)}`, 'prediction');
        }
      });
      H = top + (m.depth + 1) * rh;
    }
    return svg(H, h, 'Block diagram of the prediction at ◆');
  }
  // the prediction as a sum: one bar per part, the running total carried from row to row
  function waterfall(m, q, ctx) {
    const { lab, svg } = PG.dg(ctx), P = ctx.prefix || '', pp = A.parts(m, q);
    const il = t => (pp.kind === 'linear' ? (t.id === 'wo' ? `${t.n} other terms` : `β·z of ${sup(m.names[t.j])}`)
      : pp.kind === 'knn' ? (t.id === 'nbo' ? `${t.n} farther neighbors` : `#${t.i}: y = ${F(t.y, 2)}`)
        : `${t.yes ? 'x ≤' : 'x >'} ${F(t.parent.threshold, 3)} → ${t.node.n} points`);
    const rows = [{ id: pp.base.id, v: pp.base.v, label: pp.kind === 'linear' ? 'intercept b' : pp.kind === 'knn' ? 'mean of all y (ȳ)' : `root: all ${m.root.n} points` }]
      .concat(pp.items.map(t => ({ id: t.id, v: t.v, label: il(t) })));
    let cum = 0;
    const segs = rows.map((r, j) => { if (!j) { cum = r.v; return [0, r.v]; } const a = cum; cum += r.v; return [a, cum]; });
    segs.push([0, pp.total]);
    const lo = Math.min(0, ...segs.flat()), hi = Math.max(0, ...segs.flat()), X0 = 236, X1 = 560, sx = v => X0 + (v - lo) / (hi - lo || 1) * (X1 - X0), RH = 21, top = 24;
    const N = 1 + pp.rows, H = top + (N + 1) * RH + 6;
    let h = lab(10, 14, pp.kind === 'linear' ? 'the terms, largest first' : pp.kind === 'knn' ? 'each neighbor pulls toward its own y' : 'each answer moves to the mean of a smaller group', 'h', 'start');
    h += `<line class="rg-zero" x1="${sx(0)}" y1="${top - 2}" x2="${sx(0)}" y2="${H - 6}"/>`;
    const row = (id, label, [a, c], y, fill, sign) => `<g class="rg-w${ctx.sel === P + id ? ' on' : ''}${ctx.dim && ctx.dim.has(id) ? ' dim' : ''}" data-id="${esc(P + id)}"><rect class="bg" x="0" y="${y - 2}" width="640" height="${RH}"/>`
      + `<text class="pg-lb s" x="${X0 - 8}" y="${y + 12}" text-anchor="end">${label.length > 34 ? label.slice(0, 33) + '…' : label}</text>`
      + `<rect x="${Math.min(sx(a), sx(c)).toFixed(1)}" y="${y + 2}" width="${Math.max(1.5, Math.abs(sx(c) - sx(a))).toFixed(1)}" height="${RH - 7}" rx="2" style="fill:${fill}"/>`
      + lab(Math.max(sx(a), sx(c)) + 4, y + 12, (sign && c - a >= 0 ? '+' : '') + F(c - a, 3), 's', 'start') + '</g>';
    rows.forEach((r, j) => { h += row(r.id, r.label, segs[j], top + j * RH, j ? `var(--p-${r.v >= 0 ? 'teal' : 'rose'})` : 'var(--p-slate)', j > 0); });
    h += row('out', 'ŷ, the total', [0, pp.total], top + N * RH, 'var(--ink)', false);
    return svg(H, h, 'The prediction at ◆ as a sum of parts');
  }
  // the order of the boxes in the step-by-step replay
  function seq(m, q) {
    const pp = A.parts(m, q);
    if (m.kind === 'linear') return ['in', 'fit', 'b'].concat(...pp.items.map(t => [t.id === 'wo' ? 'fo' : 'f' + t.j, t.id]), ['sum', 'out']);
    if (m.kind === 'knn') return ['in', 'dist', 'mean'].concat(pp.items.map(t => t.id), ['avg', 'out']);
    return ['in'].concat(pp.path.map(n => 'n' + n.id), ['out']);
  }
  PG.rgviews = { diagram, waterfall, seq };   // pure, so a check can run them without a page

  PG.register('regression', function (body, api) {
    const P = api.params, HAS_DATA = !!(PG.data && window.PGA.data);
    const st = {
      preset: A.PRESETS[P.d] || P.d === 'draw' || (HAS_DATA && isExt(P.d)) ? P.d : 'outliers', n: +P.n || 30, noise: P.noise != null ? +P.noise : 0.2, seed: +P.seed || 1,
      view: ['one', 'overlay', 'side'].includes(P.view) ? P.view : 'overlay', panel: ['resid', 'coef', 'bv', 'cx'].includes(P.panel) ? P.panel : 'resid',
      mode: 'inspect', hp: { A: Object.assign({}, DEF, { method: 'ols', degree: 1 }), B: Object.assign({}, DEF, { method: 'huber', degree: 1 }) },
      show: { truth: true, resid: true, terms: false, band: false }, R: 50, fixedX: false,
      // the mode (st.mode is the click mode), the place ◆, the replay step, the guess (kind, value, point, revealed) and score
      mx: MIXES.some(x => x[0] === P.mx) ? P.mx : 'classic', q: 0.35, rev: -1, gk: P.gk === 'pt' ? 'pt' : 'y', gy: null, gpt: -1, locked: false, score: [0, 0]
    };
    for (const s of ['A', 'B']) for (const k of Object.keys(DEF)) {
      const v = P[s.toLowerCase() + '_' + k]; if (v == null) continue;
      if (k === 'method') { if (ORDER.includes(v)) st.hp[s].method = v; } else st.hp[s][k] = SEGS[k] ? v : +v;
    }
    if (st.mx !== 'classic') { st.view0 = st.view; st.view = st.mx === 'showdown' ? 'overlay' : 'one'; }
    if (isExt(st.preset) && st.preset !== 'own' && P.fx != null) st.spec = { label: +P.fl, x: P.fx === 'pca' ? 'pca' : +P.fx };
    let X = [], Y = [], SRC = [], fit = { A: null, B: null }, dragI = -1, dragging = false, dataVer = 0, BOX = BOX0, dead = false;
    // EXT: a real or uploaded table { built (PGA.data.build, kind 'target'), meta { name, text, spec, sample } }; SRC[i]: its row of point i (−1: added or moved)
    let EXT = null, extMsg = '', loading = '';
    const cache = { path: null, bv: null, cx: null, infl: null };
    const ctl = { A: {}, B: {} };

    /* ---------- layout and controls ---------- */
    const L = PG.layout(body);
    const grow = PG.grow(body, { stick: st.mx === 'classic' });   // no scrolling inside; in a mode the lab grows with the panel
    if (!document.getElementById('rg-style')) {
      const s = document.createElement('style'); s.id = 'rg-style';
      s.textContent = '.pg-stage.rg-stage{grid-template-rows:minmax(0,1.55fr) minmax(0,1fr)}.pg-stage.rg-side{grid-template-columns:1fr 1fr}.pg-stage.rg-side .rg-panel{grid-column:1/-1}'
        + '.rg-dot{font:700 1em var(--ui);color:var(--c);white-space:nowrap}.rg-two{border-top:2px solid var(--line);margin-top:.8em;padding-top:.5em}'
        + '.pg-stage.rg-mixs{position:relative;grid-template-rows:22em auto;grid-template-columns:minmax(0,1fr);align-content:start}.rg-mixs .pg-gwrap{min-height:16em}.pg-stage.rg-mixs.rg-wide{grid-template-rows:minmax(26em,1fr);grid-template-columns:minmax(0,1fr) minmax(0,1.1fr);align-content:stretch}'
        + '.pg-stage.rg-mixs.rg-wide .pg-cv{position:sticky;top:var(--pg-top);align-self:start;height:min(calc(100vh - 54px - 1.6em),36em)}.rg-diag{align-self:start}'
        + '.rg-w{cursor:pointer}.rg-w .bg{fill:transparent}.rg-w:hover .bg{fill:color-mix(in srgb,var(--ink) 7%,transparent)}.rg-w.on .bg{fill:color-mix(in srgb,var(--p-purple) 18%,transparent)}.rg-w.dim{opacity:.18}'
        + '.rg-zero{stroke:var(--ink-2);stroke-width:1;stroke-dasharray:3 3}.pg-n.rg-off{opacity:.55}.pg-n.rg-off.dim{opacity:.18}'
        + '.rg-bar2{display:flex;gap:.4em;align-items:center;flex-wrap:wrap;margin:.1em 0 .4em;font-size:.9em;color:var(--ink-2)}.rg-bar2 .btn[aria-pressed=true]{border-color:var(--ink-blue);background:color-mix(in srgb,var(--ink-blue) 12%,var(--surface))}'
        + '.rg-verdict{min-height:4.4em}.rg-sep{border-top:1px solid var(--line);margin:.7em 0 .4em}.rg-mixs .pg-guess p{margin:.3em 0}'
        + '.rg-src{font-size:.86em;line-height:1.4;padding:.5em .6em;border:1px solid var(--line);border-radius:8px;background:var(--sunk);display:flex;flex-direction:column;gap:.3em}.rg-src[hidden]{display:none}.rg-src .pg-note{font-size:.95em}.rg-cite{font-size:.9em;color:var(--ink-2)}'
        + '@media (max-width:760px){.pg-stage.rg-stage{grid-template-rows:auto}.pg-stage.rg-side{grid-template-columns:1fr}.pg-stage .pg-cv.rg-panel{min-height:62vw}.pg-stage.rg-mixs{grid-template-rows:84vw auto}.pg-stage.rg-mixs .pg-cv{min-height:0}}';
      document.head.appendChild(s);
    }
    const modeBar = PG.modes(body, MIXES, st.mx, v => setMix(v));
    // training step by step (Classic; model A): A as it is after k steps of its own training, with the fully trained
    // curve dashed. Any other change (data, a setting, the method) ends it and the full fit returns.
    // train: { k, total, unit, first, reached, eta, chunk, full } or null
    const gTrain = PG.ui.group(L.rail, 'Run · train step by step', { run: true });
    let train = null, byRunner = false;
    const TRAIN_NOTE = {
      ols: 'Training starts with every coefficient at 0: a flat line at the mean of y. Each gradient step moves the coefficients downhill on the mean squared error. The dashed curve is the exact least-squares answer.',
      ridge: 'Training starts with every coefficient at 0. Each gradient step moves downhill on the mean squared error plus the ridge penalty. The dashed curve is the exact ridge answer.',
      lasso: 'Coordinate descent: each sweep updates the coefficients one at a time, and sets one to exactly 0 when its pull on the data is smaller than λ.',
      enet: 'Coordinate descent: each sweep updates the coefficients one at a time, shrinking them with both penalties; small ones become exactly 0.',
      huber: 'Training starts from least squares. Each round gives the points far from the line less weight (they fade), then refits with those weights.',
      tree: 'The tree grows one level at a time. Each new split cuts a region where it lowers the squared error the most.',
      knn: 'Nothing to train: k-nearest neighbors only stores the points. All the work happens when it predicts.'
    };
    const SPEEDS = [['Slow', 0.01], ['Normal', 0.03], ['Fast', 0.1]];   // steps per frame; the runner reads them each frame
    const startTrain = () => {
      const full = fitOne(st.hp.A), s = full && !full.err ? A.trainSteps(full) : null;
      train = s && s.total > 0 ? Object.assign(s, { k: s.first, chunk: Math.max(1, Math.ceil(s.total / 120)), full }) : null;
      // every model takes about 4 s at Normal (1.3 s Fast, 12 s Slow), whether it has 4 steps or 300
      if (train) { const per = Math.max(1, Math.ceil(train.total / train.chunk) - train.first) / 240; SPEEDS[0][1] = per / 3; SPEEDS[1][1] = per; SPEEDS[2][1] = per * 3; }
    };
    const upTo = () => Math.min(train.total, train.k * train.chunk);
    const trainFit = () => { byRunner = true; refit(); byRunner = false; };
    const trainRun = PG.runner(gTrain, {
      playLabel: 'Train', stepLabel: 'Step', speeds: SPEEDS, speed: 1,
      step: () => {
        if (!train || upTo() >= train.total) { startTrain(); if (!train) return false; train.k--; }
        train.k++; trainFit();
        return upTo() < train.total;
      },
      reset: () => { startTrain(); if (train) trainFit(); },
      toEnd: () => { train = null; refit(); },
      visible: () => !!L.stage.offsetParent
    });
    const trainNote = PG.ui.note(gTrain, '');
    function trainUI() {
      const m = train ? train.full : fit.A, s = m && !m.err ? A.trainSteps(m) : null, head = gTrain.querySelector('.pg-gh');
      gTrain.hidden = mixOn() || !m || !!m.err;
      if (head) head.textContent = st.view === 'one' ? 'Run · train step by step' : 'Run · train model A step by step';
      trainRun.el.hidden = !s || !s.total; trainNote.textContent = TRAIN_NOTE[st.hp.A.method] || '';
      if (!s || !s.total) { if (s && !s.total) trainNote.textContent = 'Nothing to train step by step with these settings: the fit takes a single step.'; return; }
      const unit = s.unit.toLowerCase(), lr = s.eta ? ` Learning rate η = 0.5/L = ${s.eta.toPrecision(2)}.` : '';
      if (!train) { trainRun.info(s.reached ? `Fully trained: ${s.total} ${unit}${s.total === 1 ? '' : 's'}. Press Train to watch it learn.` : `Shown: the exact fit. Gradient descent gets ${s.total} steps; press Train to see how far it gets.`); trainNote.textContent += lr; return; }
      const k = upTo(), mse = fit.A && !fit.A.err ? A.mse(fit.A, X, Y) : NaN;
      trainRun.info((k === 0 ? 'Before training' : `${train.unit} ${k} of ${train.total}`) + ` · training MSE ${isFinite(mse) ? mse.toFixed(4) : '–'}` + (k >= train.total ? (train.reached ? ' · fully trained' : ' · stopped') : ''));
      trainNote.textContent += lr + (k >= train.total && !train.reached ? ` After ${train.total} steps gradient descent is still short of the exact answer (dashed): these features are badly conditioned, so some directions shrink very slowly. Try a lower degree or radial basis features.` : '');
    }
    const gData = PG.ui.group(L.rail, 'Data');
    let prevData = st.preset;
    const selData = PG.ui.select(gData, { label: 'Preset', value: st.preset, options: Object.entries(A.PRESETS).concat([['draw', 'Draw your own (empty)']]), onChange: v => pickData(v) });
    if (HAS_DATA) {
      selData.input.innerHTML = `<optgroup label="Made-up curves">${Object.entries(A.PRESETS).map(([k, t]) => `<option value="${k}">${esc(t)}</option>`).join('')}<option value="draw">Draw your own (empty)</option></optgroup><optgroup label="Real data">${SAMPLES.map(s => `<option value="${s.id}">${esc(s.name)}</option>`).join('')}</optgroup><optgroup label="Yours"><option value="own">Your data (paste or upload)…</option></optgroup>`;
      selData.input.value = st.preset;
    }
    const srcCard = PG.el(gData, 'div', 'rg-src'); srcCard.hidden = true;
    if (HAS_DATA) PG.ui.buttons(gData, [{ label: 'Your data…', primary: true, title: 'Paste or upload a table, or open a real dataset', onClick: () => openData() }, { label: 'Download CSV', title: 'Save the points on the plot as a table', onClick: () => exportCSV() }]);
    const sN = PG.ui.slider(gData, { label: 'Points', min: 5, max: 150, step: 5, value: st.n, onChange: v => { st.n = v; newData(); } });
    const sNoise = PG.ui.slider(gData, { label: 'Noise σ', min: 0, max: 0.6, step: 0.02, value: st.noise, fmt: v => v.toFixed(2), onChange: v => { st.noise = v; newData(); } });
    const bNew = PG.ui.buttons(gData, [{ label: 'New sample', onClick: () => { st.seed++; newData(); } }]);
    PG.ui.seg(gData, { label: 'Clicking the plot', value: 'inspect', options: [['inspect', 'Inspect', 'Click to explain (or move ◆); drag a point to move it'], ['add', '+ Add', 'Click to add a point'], ['erase', 'Erase', 'Click a point to remove it']], onChange: v => { st.mode = v; } });

    const gView = PG.ui.group(L.rail, 'View');
    const segView = PG.ui.seg(gView, { label: 'Models', value: st.view, options: [['one', 'One'], ['overlay', 'Two, overlaid'], ['side', 'Side by side']], onChange: v => { st.view = v; insp.pin(null); buildStage(); syncRail(); refit(); } });
    PG.ui.seg(gView, { label: 'Lower panel', value: st.panel, options: [['resid', 'Residuals'], ['coef', 'Coefficients'], ['bv', 'Bias–variance'], ['cx', 'Error vs complexity']], onChange: v => { st.panel = v; insp.pin(null); save(); computePanel(); draw(); insp.refresh(); } });
    const gA = PG.ui.group(L.rail, 'Model'), gB = PG.ui.group(L.rail, 'Second model');
    const gShow = PG.ui.group(L.rail, 'Show');
    PG.ui.check(gShow, { label: 'True curve (dashed)', value: st.show.truth, onChange: v => { st.show.truth = v; draw(); } });
    PG.ui.check(gShow, { label: 'Noise band ±2σ', value: st.show.band, onChange: v => { st.show.band = v; draw(); } });
    PG.ui.check(gShow, { label: 'Residuals as segments', value: st.show.resid, onChange: v => { st.show.resid = v; draw(); } });
    PG.ui.check(gShow, { label: 'Each term β·z(x) (linear models)', value: st.show.terms, onChange: v => { st.show.terms = v; draw(); } });
    const met = PG.ui.metrics(L.rail, ['Train MSE', '5-fold CV MSE', 'Test MSE']);
    // two models: one row each, so B's scores are not left out (the tiles above then show A)
    const metAB = PG.el(L.rail, 'div', 'pg-abt'); metAB.hidden = true;
    const metNote = PG.ui.note(L.rail, '');

    const mixOn = () => st.mx !== 'classic';
    const hidFit = () => st.mx === 'guess' && st.gk === 'y' && !st.locked;   // the curve and everything that gives ŷ away
    const hidLev = () => st.mx === 'guess' && !st.locked;                    // leverage, Cook's distance, Huber weights
    function setMix(v) {
      stopStory();
      if (v !== 'classic' && st.mx === 'classic') st.view0 = st.view;
      st.view = v === 'classic' ? (st.view0 || st.view) : v === 'showdown' ? 'overlay' : 'one';
      segView.set(st.view, true);
      st.mx = v; st.rev = -1; resetGuess(); insp.hover(null);
      modeBar.set(v); grow.stick(v === 'classic');
      if (v === 'showdown' && st.hp.B.method === st.hp.A.method) st.hp.B.method = st.hp.A.method === 'knn' ? 'ols' : 'knn';
      insp.pin(null); buildStage(); syncRail(); refit();
    }

    function modelControls(slot) {
      const g = slot === 'A' ? gA : gB, h = st.hp[slot];
      g.innerHTML = ''; ctl[slot] = {};
      PG.ui.abHead(g, st.view === 'one' ? null : slot, slot === 'A' ? (st.view === 'one' ? 'Model' : 'Model A (blue)') : st.mx === 'showdown' ? 'Model B (the rival, orange)' : 'Model B (orange)', slot === 'A' ? 'blue' : 'orange');
      PG.ui.select(g, { label: 'Method', value: h.method, options: ORDER.map(k => [k, A.METHODS[k].name]), onChange: v => { h.method = v; modelControls(slot); refit(); } });
      const keys = relevant(h);
      if (keys.includes('basis')) PG.ui.seg(g, { label: 'Features φ(x)', value: h.basis, options: [['poly', 'Polynomial'], ['rbf', 'Radial basis']], onChange: v => { h.basis = v; modelControls(slot); refit(); } });
      const sl = (key, o) => { ctl[slot][key] = PG.ui.slider(g, Object.assign({ value: h[key], onInput: v => { h[key] = v; refitSoon(); } }, o)); };
      if (keys.includes('degree')) sl('degree', { label: 'Polynomial degree', min: 1, max: 12 });
      if (keys.includes('centers')) sl('centers', { label: 'Basis functions', min: 2, max: 20 });
      if (keys.includes('width')) sl('width', { label: 'Width s', min: 0.05, max: 0.8, step: 0.01, fmt: v => v.toFixed(2) });
      if (keys.includes('lambda')) sl('lambda', Object.assign({ label: 'Penalty λ', fmt: v => v.toPrecision(2) }, logS(1e-5, 3)));
      if (keys.includes('rho')) sl('rho', { label: 'L1 share ρ', min: 0.05, max: 0.95, step: 0.05, fmt: v => v.toFixed(2) });
      if (keys.includes('epsilon')) sl('epsilon', { label: 'Huber threshold ε', min: 1, max: 3, step: 0.05, fmt: v => v.toFixed(2) });
      if (keys.includes('alpha')) sl('alpha', Object.assign({ label: 'L2 penalty α', fmt: v => v.toPrecision(2) }, logS(1e-5, 1)));
      if (keys.includes('k')) sl('k', { label: 'Neighbors k', min: 1, max: 40 });
      if (keys.includes('weights')) PG.ui.seg(g, { label: 'Average', value: h.weights, options: [['uniform', 'Equal'], ['distance', '1 / distance']], onChange: v => { h.weights = v; refit(); } });
      if (keys.includes('maxDepth')) sl('maxDepth', { label: 'Maximum depth', min: 1, max: 10 });
      if (keys.includes('minLeaf')) sl('minLeaf', { label: 'Minimum points per leaf', min: 1, max: 15 });
      if (LIN[h.method]) PG.ui.note(g, 'Features are standardized (mean 0, variance 1) before fitting, so the penalty treats them alike.');
    }
    function syncRail() { gView.hidden = mixOn(); gB.hidden = st.view === 'one'; modelControls('A'); if (st.view !== 'one') modelControls('B'); }

    /* ---------- stage ---------- */
    let mains = [], panel = null, diag = null;
    function buildStage() {
      [...L.stage.children].forEach(c => { if (!c.classList.contains('pgd-ov')) c.remove(); });   // keep the drop overlay
      panel = null; diag = null;
      if (mixOn()) {
        // one plot, and beside or under it the panel with the diagram, the sums, the errors or the guess
        L.stage.className = 'pg-stage rg-mixs';
        const c = PG.canvas(L.stage, { label: 'The data, the fitted curve and the place ◆', drag: true });
        mains = [{ c, slot: 'A' }]; attachMain(mains[0]);
        diag = PG.dpanel(L.stage, { onBox: id => boxClick(id), onHover: id => { if (st.mx !== 'guess' || st.locked) insp.hover(id ? boxSel(id) : null); } });
        diag.classList.add('rg-diag'); diag.addEventListener('click', panelAct);
        sideBySide(); return;
      }
      L.stage.className = 'pg-stage rg-stage' + (st.view === 'side' ? ' rg-side' : '');
      const slots = st.view === 'side' ? ['A', 'B'] : ['A'];
      mains = slots.map(s => { const c = PG.canvas(L.stage, { label: 'The data, the fitted curves and their residuals', drag: true }); return { c, slot: s }; });
      panel = PG.canvas(L.stage, { label: 'Lower panel: residuals, coefficients, bias and variance, or error against complexity', cls: 'rg-panel', drag: true });
      mains.forEach(attachMain); attachPanel();
    }
    // a wide stage puts the panel beside the plot, a narrow one under it (by width only: the height follows the panel)
    const sideBySide = () => { if (diag) L.stage.classList.toggle('rg-wide', L.stage.clientWidth > 860); };

    /* ---------- data and fitting ---------- */
    const hasTruth = () => st.preset !== 'draw' && !isExt(st.preset);
    function newData() {
      const ext = isExt(st.preset);
      sN.el.hidden = sNoise.el.hidden = bNew.el.hidden = ext;
      BOX = ext ? BOXE : BOX0;
      if (ext && (!EXT || (EXT.meta.sample || 'own') !== st.preset)) {
        const want = st.preset; X = []; Y = []; SRC = []; EXT = null; loadExt();
        if (st.preset !== want || EXT) return;   // loadExt already finished the job (a remembered table, or the fallback with its message)
      }
      else if (ext) { X = EXT.built.X.map(p => p[0]); Y = EXT.built.X.map(p => p[1]); SRC = EXT.built.rows.slice(); }
      else if (st.preset === 'draw') { X = []; Y = []; SRC = []; }
      else { const D = A.makeData(st.preset, { n: st.n, noise: st.noise, seed: st.seed }); X = D.x; Y = D.y; SRC = X.map(() => -1); }
      if (!ext) EXT = null;
      prevData = st.preset; paintSrc(); extMsg = '';   // a message shows once, with the data it is about
      dataVer++; insp.pin(null); refit();
    }
    // a sample from its file, or your own table from this browser's storage (links never carry it)
    function loadExt() {
      const want = st.preset, s = SAMPLES.find(x => x.id === want), back = msg => { extMsg = msg; st.spec = null; st.preset = 'outliers'; selData.input.value = 'outliers'; newData(); };
      if (!s) {
        const m = PG.data.recall('regression');
        if (m && m.text) { const b = PGA.data.build(PGA.data.parse(m.text), Object.assign({}, m.spec, { kind: 'target' })); if (!b.error) { useExt(b, m); return; } }
        back('Your own table is not part of the link and was not remembered in this browser, so the lab opened "Line with outliers". Choose “Your data…” to open it again.'); return;
      }
      loading = s.name;
      PG.data.sample(s).then(text => {
        if (dead || st.preset !== want) return;
        loading = '';
        const spec = Object.assign({ maxRows: 200, seed: 1 }, st.spec || s.spec, { kind: 'target' }), b = PGA.data.build(PGA.data.parse(text), spec);
        if (b.error) { back(b.error); return; }
        useExt(b, { name: s.name, text, spec, sample: s.id });
      }, () => { if (dead) return; loading = ''; back(`${s.name} could not be loaded. Check the connection and try again.`); });
    }
    function useExt(b, meta) { EXT = { built: b, meta }; st.preset = meta.sample || 'own'; st.spec = meta.spec; selData.input.value = st.preset; newData(); }
    function pickData(v) {
      loading = '';
      if (v === 'own' && !(EXT && !EXT.meta.sample) && !PG.data.recall('regression')) { selData.input.value = prevData; openData(); return; }
      st.preset = v; st.spec = null; newData();
    }
    function openData(file) {
      PG.data.open({
        host: body, kind: 'target', title: 'The Regression lab needs a number to predict (the target) and one number column for the horizontal axis.',
        samples: SAMPLES, maxRows: 200, file,
        current: EXT && !file ? Object.assign({ remembered: !EXT.meta.sample && !!PG.data.recall('regression') }, EXT.meta) : null,
        onUse: (b, meta) => {
          if (!meta.sample) { if (meta.remembered) { if (!PG.data.remember('regression', meta)) extMsg = 'This browser would not store the table (too large or private mode); it stays until you leave the page.'; } else PG.data.forget('regression'); }
          useExt(b, meta);
        }
      });
    }
    function exportCSV() {
      const ax = EXT ? EXT.built.axes : null, head = ax ? [ax[0].name, ax[1].name] : ['x', 'y'];
      const rows = X.map((x, i) => (ax ? [PGA.data.unscale(ax[0], x), PGA.data.unscale(ax[1], Y[i])] : [x, Y[i]]).map(v => +v.toPrecision(6)));
      PG.data.download((EXT ? EXT.meta.name.replace(/\.\w+$/, '').replace(/\W+/g, '-').toLowerCase() : st.preset) + '-points.csv', PGA.data.toCSV(head, rows));
    }
    function paintSrc() {
      if (!EXT) { srcCard.hidden = !extMsg; srcCard.innerHTML = extMsg ? `<p class="pg-note">${esc(extMsg)}</p>` : ''; return; }
      const b = EXT.built;
      srcCard.hidden = false;
      srcCard.innerHTML = `<div><b>${esc(EXT.meta.name)}</b> <span class="pg-note">· ${b.X.length} of ${b.report.rows} rows</span></div><div class="pg-note">x: ${esc(b.axes[0].name)}<br>y (to predict): ${esc(b.axes[1].name)}</div>` + (extMsg ? `<p class="pg-note">${esc(extMsg)}</p>` : '');
    }
    const truthPreset = () => (hasTruth() ? st.preset : 'linear');
    let saveT = 0;
    function save() { clearTimeout(saveT); saveT = setTimeout(saveNow, 350); }
    function saveNow() {
      const ext = isExt(st.preset), vw = st.mx === 'classic' ? st.view : st.view0 || 'overlay', o = { d: st.preset, n: ext ? '' : st.n, noise: ext ? '' : st.noise, seed: ext ? '' : st.seed, view: vw, panel: st.panel };
      if (ext && st.preset !== 'own' && st.spec) Object.assign(o, { fl: st.spec.label, fx: st.spec.x });
      if (st.mx !== 'classic') o.mx = st.mx;
      if (st.mx === 'guess' && st.gk === 'pt') o.gk = 'pt';
      for (const s of vw === 'one' && st.view === 'one' ? ['A'] : ['A', 'B']) for (const k of relevant(st.hp[s])) o[s.toLowerCase() + '_' + k] = st.hp[s][k];
      api.save(o);
    }
    function fitOne(h, x, y, quick) {
      if (loading) return { err: `Loading ${loading}…` };
      x = x || X; y = y || Y;
      if (x.length < 2) return { err: 'Add at least two points (choose "+ Add" and click the plot).' };
      try {
        const q = Object.assign({}, h, { maxIt: quick ? 400 : 1500, tol: 1e-10 });
        if (h.method === 'lasso' || h.method === 'enet') q.maxIt = quick ? 3000 : 20000;
        const t0 = performance.now(), m = A.fit(x, y, q); m.ms = performance.now() - t0; m.hp = h; return m;
      } catch (e) { return { err: 'This model could not be fitted to these points (' + e.message + ').' }; }
    }
    let soon = 0;
    function refitSoon() { cancelAnimationFrame(soon); soon = requestAnimationFrame(() => refit(true)); }
    function refit(quick) {
      if (!byRunner && train) { train = null; trainRun.stop(); }   // any other change ends training step by step
      fit.A = train ? fitOne(Object.assign({}, st.hp.A, { upTo: upTo() })) : fitOne(st.hp.A, null, null, quick || dragging);
      fit.B = st.view === 'one' ? null : fitOne(st.hp.B, null, null, quick || dragging);
      if (mixOn()) {
        stopStory(); st.rev = -1;
        if (st.mx === 'guess') resetGuess();   // the answer changed, so the old guess no longer counts
        errs = null; clearTimeout(errT);
        if (st.mx === 'showdown') errT = setTimeout(() => { computeErrs(); renderMix(); insp.refresh(); }, dragging ? 400 : 40);
        const s = insp.pinned;   // a box that no longer exists (a lower degree, a smaller k, a shallower tree) falls back to the prediction
        if (s && s.kind === 'box') { const m = fit[s.slot]; if (!m || m.err || !(s.id[0] === 'e' && s.id[1] === '-') && !card(m, s.id, s.slot)) insp.pin(null); }
      }
      save(); metrics(!dragging && !byRunner); if (!mixOn()) schedulePanel(); draw(); renderMix(); insp.refresh(); trainUI();
    }
    let testSet = null;
    const getTest = () => { if (!testSet || testSet.key !== truthPreset() + st.noise) testSet = Object.assign(A.makeData(truthPreset(), { n: 300, noise: st.noise, seed: 99991, clean: true }), { key: truthPreset() + st.noise }); return testSet; };
    function metrics(full) {
      const m = fit.A;
      if (!m || m.err) { met.set('–', '–', '–'); metAB.hidden = true; metNote.textContent = m ? m.err : ''; return; }
      const ext = isExt(st.preset), truth = hasTruth(), ts = truth ? getTest() : null;
      // an imported table: the fit runs on rescaled numbers, the scores are given back in the y column's own units
      const ay = EXT && ext ? EXT.built.axes[1] : null, u = v => (ay ? v / (ay.a * ay.a) : v);
      const scores = (mm, h) => {
        if (!mm || mm.err) return null;
        const cv = full && X.length >= 5 ? A.cvMSE(X, Y, Object.assign({}, h, { maxIt: 400, tol: 1e-8 }), 5, 5) : NaN;
        return [F(u(A.mse(mm, X, Y)), 4), full ? (X.length >= 5 ? F(u(cv), 4) : 'need 5') : '…', truth ? F(A.mse(mm, ts.x, ts.y), 4) : 'none'];
      };
      const sA = scores(m, st.hp.A);
      met.set(...sA);
      const two = st.view !== 'one', sB = two ? scores(fit.B, st.hp.B) : null;
      metAB.hidden = !two;
      if (two) {
        const row = (k, col, s, mm) => `<tr><th><span class="pg-abb" style="--abc:var(--p-${col})" aria-hidden="true">${k}</span> ${mm && !mm.err ? esc(A.METHODS[mm.method].name) : 'not fitted'}</th>${(s || ['–', '–', '–']).map(v => `<td>${v}</td>`).join('')}</tr>`;
        metAB.innerHTML = `<table><caption>Both models, scored on the same points</caption><tr><th></th><th>Train</th><th>5-fold CV</th><th>Test</th></tr>${row('A', 'blue', sA, m)}${row('B', 'orange', sB, fit.B)}</table>`;
      }
      let note = `${st.view === 'one' ? '' : 'Model A: '}${A.METHODS[m.method].name}, fitted in ${m.ms < 1 ? '<1' : m.ms.toFixed(0)} ms. Effective degrees of freedom ${F(m.df, 1)}. `;
      if (m.converged === false) note += 'The solver stopped at its iteration cap before full convergence; the fit shown is close but not exact. ';
      if (m.minNorm) note += 'More features than points: the least-squares answer is not unique, so the minimum-norm one is shown. ';
      if (m.method === 'lasso' || m.method === 'enet') note += `${m.nonzero} of ${m.p} coefficients are nonzero. `;
      if (m.method === 'huber') note += `Fitted scale σ = ${F(m.sigma, 3)}; ${m.weights.filter(w => w < 1).length} points are down-weighted. `;
      note += ext ? `Real data has no true curve, so there are no fresh test points: trust the five-fold CV estimate. MSE is in the units of ${EXT ? EXT.built.axes[1].name : 'y'}, squared.`
        : st.preset === 'draw' ? 'Your own points have no true curve, so there are no fresh test points: trust the five-fold CV estimate (it needs 5 points).'
        : 'Test points are fresh draws from the true curve. MSE is the mean squared error; train is on the points shown, CV holds out a fifth at a time.';
      metNote.textContent = note;
    }

    /* ---------- lower-panel computations (only for the open panel, after edits settle) ---------- */
    let pTimer = 0;
    function schedulePanel() { clearTimeout(pTimer); pTimer = setTimeout(() => { if (mixOn()) return; computePanel(); draw(); insp.refresh(); }, dragging ? 260 : st.panel === 'bv' || st.panel === 'cx' ? 220 : 30); }
    const keyOf = (h, extra) => JSON.stringify(relevant(h).map(k => h[k])) + '|' + extra;
    function computePanel() {
      if (mixOn()) return;
      const h = st.hp.A;
      if (st.panel === 'coef' && PEN[h.method] && X.length >= 2) {
        const hk = Object.assign({}, h, { lambda: 0 }), key = keyOf(hk, dataVer + ':' + X.length + ':' + (dragging ? 'd' : ''));
        if (!cache.path || cache.path.key !== key) { try { cache.path = Object.assign(A.coefPath(X, Y, h, A.lambdaGrid(dragging ? 31 : 61)), { key }); } catch (e) { cache.path = null; } }
      }
      if (st.panel === 'bv' && hasTruth()) {
        const extra = [st.preset, st.n, st.noise, st.seed, st.R, st.fixedX].join(','), grid = Array.from({ length: 101 }, (_, i) => -1 + i / 50);
        const run = hh => A.biasVariance(st.preset, hh, { n: st.n, noise: st.noise, R: st.R, seed: st.seed, grid, fixedX: st.fixedX });
        const kA = keyOf(st.hp.A, extra), kB = st.view === 'one' ? '' : keyOf(st.hp.B, extra);
        if (!cache.bv || cache.bv.kA !== kA) cache.bv = { kA, A: run(st.hp.A), kB: '', B: null };
        if (kB && cache.bv.kB !== kB) { cache.bv.kB = kB; cache.bv.B = run(st.hp.B); }
        if (!kB) { cache.bv.kB = ''; cache.bv.B = null; }
      }
      if (st.panel === 'cx' && X.length >= 2) {
        const key = keyOf(Object.assign({}, h, { degree: 0, centers: 0, k: 0, maxDepth: 0 }), dataVer + ':' + X.length + ':' + truthPreset() + st.noise);
        if (!cache.cx || cache.cx.key !== key) cache.cx = Object.assign(A.complexityCurve(X, Y, h, { preset: truthPreset(), noise: st.noise }), { key });
      }
    }
    const dirty = () => { dataVer++; };

    /* ---------- drawing ---------- */
    const slotCol = (s, C) => (s === 'B' ? C.orange : C.blue);
    function curve(ctx, v, f, col, lw, dash) {
      ctx.beginPath(); let started = false;
      for (let px = v.X(-1); px <= v.X(1) + 0.5; px += 2) { const x = v.ix(px), yv = f(x); if (!isFinite(yv)) { started = false; continue; } const py = Math.max(-50, Math.min(v.h + 50, v.Y(yv))); started ? ctx.lineTo(px, py) : ctx.moveTo(px, py); started = true; }
      ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.setLineDash(dash || []); ctx.stroke(); ctx.setLineDash([]);
    }
    // the table's own values and names along the edges (the math uses the rescaled numbers)
    const tick = (ax, s) => { const v = PGA.data.unscale(ax, s); return Math.abs(v) >= 1e5 || (v !== 0 && Math.abs(v) < 1e-4) ? v.toExponential(3) : String(+v.toPrecision(4)); };
    function axes(ctx, v, C, xl, main) {
      ctx.strokeStyle = C.line; ctx.lineWidth = 1;
      const ext = EXT && main;
      for (const t of [-1, -0.5, 0, 0.5, 1]) { ctx.beginPath(); ctx.moveTo(v.X(t), 0); ctx.lineTo(v.X(t), v.h); ctx.globalAlpha = t === 0 ? 0.9 : 0.4; ctx.stroke(); ctx.globalAlpha = 1; if (!ext) PG.text(ctx, String(t), v.X(t) + 3, v.h - 8, { C, size: 10, color: C.ink2 }); }
      if (ext) {
        const ax = EXT.built.axes, o = { C, size: 10.5, halo: true, color: C.ink2 };
        for (const s of [-0.9, 0.9]) PG.text(ctx, tick(ax[0], s), v.X(s), v.h - 8, Object.assign({}, o, { align: 'center' }));
        PG.text(ctx, 'x · ' + ax[0].name, v.X(0), v.h - 8, Object.assign({}, o, { align: 'center', size: 11 }));
        ctx.save(); ctx.translate(v.w - 9, v.h / 2); ctx.rotate(Math.PI / 2);
        PG.text(ctx, 'y · ' + ax[1].name, 0, 0, Object.assign({}, o, { align: 'center', size: 11 }));
        for (const s of [-0.9, 0.9]) PG.text(ctx, tick(ax[1], s), v.Y(s) - v.h / 2, 0, Object.assign({}, o, { align: 'center' }));
        ctx.restore();
      } else if (xl) PG.text(ctx, xl, v.w - 6, v.h - 8, { C, size: 10.5, align: 'right', color: C.ink2 });
    }
    function selX() { if (mixOn()) return st.mx === 'guess' && st.gk === 'pt' ? null : st.q; const s = insp.active(); if (!s) return null; if (s.kind === 'q') return s.x; if (s.kind === 'pt' && X[s.id] != null) return X[s.id]; return null; }
    // the replay of Step by step: what has been revealed so far (null when no replay is under way)
    function storyState(m) {
      if (st.mx !== 'steps' || !m || m.err || st.rev < 0) return null;
      const s = seq(m, st.q); if (st.rev >= s.length - 1) return null;
      return { seen: new Set(s.slice(0, st.rev + 1)), pp: A.parts(m, st.q) };
    }
    function drawStory(ctx, v, C, m, ss) {
      const q = st.q, px = v.X(q), mark = yv => { ctx.beginPath(); ctx.arc(px, v.Y(yv), 6, 0, 7); ctx.fillStyle = C.surface; ctx.fill(); ctx.strokeStyle = C.purple; ctx.lineWidth = 2.8; ctx.stroke(); };
      if (m.kind === 'linear') {
        // the curve so far: the intercept, then one term at a time
        const js = [].concat(...ss.pp.items.filter(t => ss.seen.has(t.id)).map(t => (t.id === 'wo' ? t.rest.map(r => r.j) : [t.j]))), b = ss.seen.has('b') ? m.b0 : null;
        if (b == null) return;
        const f = x => { const z = m.feats(x).z; let s = b; for (const j of js) s += m.beta[j] * z[j]; return s; };
        curve(ctx, v, f, C.purple, 2.6); mark(f(q));
        PG.text(ctx, `so far: b${js.length ? ` + ${js.length} term${js.length > 1 ? 's' : ''}` : ''}`, px + 10, v.Y(f(q)) - 12, { C, size: 11, bold: true, halo: true, color: C.purple });
      } else if (m.kind === 'knn') {
        if (!ss.seen.has('mean')) return;
        const us = [].concat(...ss.pp.items.filter(t => ss.seen.has(t.id)).map(t => (t.id === 'nbo' ? t.rest : [t]))), yv = us.reduce((a, u) => a + u.v, m.ybar);
        us.forEach(u => { ctx.beginPath(); ctx.moveTo(px, v.Y(yv)); ctx.lineTo(v.X(X[u.i]), v.Y(Y[u.i])); ctx.strokeStyle = PG.rgba(C.purple, 0.7); ctx.lineWidth = 1.4; ctx.stroke(); });
        mark(yv);
      } else {
        const seenN = ss.pp.path.filter(n => ss.seen.has('n' + n.id)); if (!seenN.length) return;
        const nd = seenN[seenN.length - 1], lo = Math.max(-1.06, nd.lo), hi = Math.min(1.06, nd.hi);
        ctx.fillStyle = PG.rgba(C.purple, 0.13); ctx.fillRect(v.X(lo), 0, v.X(hi) - v.X(lo), v.h);
        ctx.strokeStyle = C.purple; ctx.lineWidth = 2.2; ctx.beginPath(); ctx.moveTo(v.X(lo), v.Y(nd.value)); ctx.lineTo(v.X(hi), v.Y(nd.value)); ctx.stroke(); mark(nd.value);
      }
    }
    // Showdown: purple between the two curves
    function drawGap(ctx, v, C) {
      const a = fit.A, b = fit.B; if (!a || a.err || !b || b.err) return;
      const cl = yv => Math.max(-50, Math.min(v.h + 50, v.Y(yv)));
      ctx.beginPath();
      for (let px = v.X(-1); px <= v.X(1); px += 3) ctx.lineTo(px, cl(a.predict(v.ix(px))));
      for (let px = v.X(1); px >= v.X(-1); px -= 3) ctx.lineTo(px, cl(b.predict(v.ix(px))));
      ctx.closePath(); ctx.fillStyle = PG.rgba(C.purple, 0.22); ctx.fill();
    }
    function drawMain(o, C) {
      const { ctx, w, h } = o.c.fit(), v = PG.view(BOX, w, h, { pad: 8 });
      ctx.fillStyle = C.surface; ctx.fillRect(0, 0, w, h);
      axes(ctx, v, C, 'x', true);
      ctx.strokeStyle = C.line; ctx.beginPath(); ctx.moveTo(0, v.Y(0)); ctx.lineTo(w, v.Y(0)); ctx.stroke();
      const tp = truthPreset(), slots = st.view === 'overlay' ? ['A', 'B'] : [o.slot], m0 = fit[o.slot], mix = mixOn(), hf = hidFit(), hl = hidLev(), ss = storyState(m0);
      if (st.show.band && hasTruth()) {
        ctx.beginPath(); for (let px = v.X(-1); px <= v.X(1); px += 3) { const x = v.ix(px); ctx.lineTo(px, v.Y(A.trueF(tp, x) + 2 * A.noiseSd(tp, x, st.noise))); }
        for (let px = v.X(1); px >= v.X(-1); px -= 3) { const x = v.ix(px); ctx.lineTo(px, v.Y(A.trueF(tp, x) - 2 * A.noiseSd(tp, x, st.noise))); }
        ctx.closePath(); ctx.fillStyle = PG.rgba(C.green, 0.1); ctx.fill();
      }
      // bias–variance fan: one thin curve per resampled training set
      if (!mix && st.panel === 'bv' && cache.bv) for (const s of slots) {
        const b = s === 'A' ? cache.bv.A : cache.bv.B; if (!b) continue;
        const col = slotCol(s, C);
        ctx.lineWidth = 1; ctx.strokeStyle = PG.rgba(col, Math.max(0.05, 3 / b.R));
        for (const pr of b.preds) { ctx.beginPath(); pr.forEach((yv, j) => { const px = v.X(b.grid[j]), py = Math.max(-50, Math.min(h + 50, v.Y(yv))); j ? ctx.lineTo(px, py) : ctx.moveTo(px, py); }); ctx.stroke(); }
        ctx.beginPath(); b.mean.forEach((yv, j) => { const px = v.X(b.grid[j]), py = v.Y(yv); j ? ctx.lineTo(px, py) : ctx.moveTo(px, py); }); ctx.strokeStyle = col; ctx.lineWidth = 2.4; ctx.setLineDash([7, 4]); ctx.stroke(); ctx.setLineDash([]);
      }
      if (st.show.truth && hasTruth()) curve(ctx, v, x => A.trueF(tp, x), C.green, 2, [5, 4]);
      if (st.mx === 'showdown') drawGap(ctx, v, C);
      const q = selX(), sel = insp.active(), inner = m0 && !m0.err && q != null && !hf && !ss;
      // what the model looks like inside at the inspected place
      if (inner) {
        if (m0.kind === 'tree') { const lf = m0.leafOf(q), lo = Math.max(-1.06, lf.lo), hi = Math.min(1.06, lf.hi); ctx.fillStyle = PG.rgba(C.purple, 0.12); ctx.fillRect(v.X(lo), 0, v.X(hi) - v.X(lo), h); }
        if (m0.kind === 'knn') { const nb = m0.neighbors(q), lo = Math.min(...nb.map(t => X[t.i])), hi = Math.max(...nb.map(t => X[t.i])); ctx.fillStyle = PG.rgba(C.purple, 0.1); ctx.fillRect(v.X(lo), 0, Math.max(2, v.X(hi) - v.X(lo)), h); }
      }
      if (st.show.terms && !hf) for (const s of slots) {
        const m = fit[s]; if (!m || m.err || m.kind !== 'linear') continue;
        m.beta.forEach((b, j) => curve(ctx, v, x => b * (m.fm.phi(x)[j] - m.mu[j]) / m.sd[j], PG.rgba(C.P[(j + 2) % 8], 0.75), 1.2));
        curve(ctx, v, () => m.b0, PG.rgba(C.ink2, 0.6), 1, [2, 3]);
      }
      if (st.show.resid && !hf) { const m = m0; if (m && !m.err) { ctx.lineWidth = 1.3; ctx.strokeStyle = PG.rgba(C.rose, 0.75); X.forEach((x, i) => { ctx.beginPath(); ctx.moveTo(v.X(x), v.Y(Y[i])); ctx.lineTo(v.X(x), v.Y(m.fitted[i])); ctx.stroke(); }); } }
      if (train && !hf && !mix && slots.includes('A')) curve(ctx, v, train.full.predict, PG.rgba(slotCol('A', C), 0.5), 2, [7, 5]);   // where training is heading
      if (!hf) for (const s of slots) { const m = fit[s]; if (m && !m.err) curve(ctx, v, m.predict, ss ? PG.rgba(slotCol(s, C), 0.3) : slotCol(s, C), s === o.slot ? 2.8 : 2.4); }
      if (ss) drawStory(ctx, v, C, m0, ss);
      // points: size by leverage, halo by Cook's distance (least squares), fill by Huber weight
      const lev = !hl && m0 && !m0.err && m0.lev && (m0.method === 'ols' || m0.method === 'ridge') ? m0.lev : null, cook = !hl && m0 && !m0.err ? m0.cook : null, hw = !hl && m0 && !m0.err && m0.method === 'huber' ? m0.weights : null;
      const cut = 4 / Math.max(1, X.length), selP = !mix && sel && sel.kind === 'pt' ? sel.id : -1;
      let nb = null; if (inner && m0.kind === 'knn') nb = new Set(m0.neighbors(q).map(t => t.i));
      let mem = null; if (inner && m0.kind === 'tree') mem = new Set(m0.members(m0.leafOf(q)));
      X.forEach((x, i) => {
        const px = v.X(x), py = v.Y(Y[i]), r = lev ? Math.min(13, 3.4 + 10 * lev[i]) : 4.4;
        if (cook && cook[i] > cut) { ctx.beginPath(); ctx.arc(px, py, r + 3.5, 0, 7); ctx.strokeStyle = PG.rgba(C.rose, 0.9); ctx.lineWidth = Math.min(6, 1.5 + 1.5 * cook[i] / cut); ctx.stroke(); }
        ctx.beginPath(); ctx.arc(px, py, r, 0, 7);
        ctx.fillStyle = hw ? PG.rgba(C.slate, 0.15 + 0.8 * hw[i]) : (nb && nb.has(i)) || (mem && mem.has(i)) ? C.purple : C.slate; ctx.fill();
        ctx.strokeStyle = hw && hw[i] < 1 ? C.slate : PG.rgba(C.surface, 0.9); ctx.lineWidth = 1.2; ctx.stroke();
        if (i === selP || i === dragI) { ctx.beginPath(); ctx.arc(px, py, r + 6, 0, 7); ctx.strokeStyle = C.ink; ctx.lineWidth = 2; ctx.stroke(); }
      });
      if (q != null) {
        ctx.strokeStyle = PG.rgba(C.purple, 0.7); ctx.lineWidth = 1.2; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(v.X(q), 0); ctx.lineTo(v.X(q), h); ctx.stroke(); ctx.setLineDash([]);
        if (!hf && !ss) for (const s of slots) { const m = fit[s]; if (!m || m.err) continue; const yq = m.predict(q); ctx.beginPath(); ctx.arc(v.X(q), v.Y(yq), 5.5, 0, 7); ctx.fillStyle = C.surface; ctx.fill(); ctx.strokeStyle = slotCol(s, C); ctx.lineWidth = 2.6; ctx.stroke(); }
        if (nb) m0.neighbors(q).forEach(t => { ctx.beginPath(); ctx.moveTo(v.X(q), v.Y(m0.predict(q))); ctx.lineTo(v.X(X[t.i]), v.Y(Y[t.i])); ctx.strokeStyle = PG.rgba(C.purple, 0.6); ctx.lineWidth = 1.2; ctx.stroke(); });
      }
      if (mix) drawMarks(ctx, v, C, m0);
      // legend
      let ly = 14;
      if (!hf) for (const s of slots) { PG.text(ctx, (st.view === 'one' ? '' : s + ' · ') + short(st.hp[s]), 10, ly, { C, bold: true, size: 12.5, halo: true, color: slotCol(s, C) }); ly += 17; }
      if (st.show.truth && hasTruth()) { PG.text(ctx, '- - true curve f(x)', 10, ly, { C, size: 11, halo: true, color: C.green }); ly += 15; }
      if (train && !hf && !mix && slots.includes('A')) PG.text(ctx, '- - ' + (st.view === 'one' ? '' : 'A ') + 'fully trained', 10, ly, { C, size: 11, halo: true, color: slotCol('A', C) });
      if (lev) PG.text(ctx, 'point size = leverage' + (cook ? ' · red ring: Cook\'s D > 4/n' : ''), w - 8, 14, { C, size: 10.5, halo: true, align: 'right', color: C.ink2 });
      if (hw) PG.text(ctx, 'faded points = down-weighted by Huber', w - 8, 14, { C, size: 10.5, halo: true, align: 'right', color: C.ink2 });
      if (m0 && m0.err) PG.text(ctx, m0.err, w / 2, h / 2, { C, align: 'center', size: 13, halo: true, color: C.ink2 });
      o.v = v;
    }
    // the modes' marks: ◆ on the x axis, the guess, and the most influential point once revealed
    function drawMarks(ctx, v, C, m) {
      const px = v.X(st.q), py = v.h - 24;
      if (!(st.mx === 'guess' && st.gk === 'pt')) { ctx.beginPath(); ctx.moveTo(px, py - 8); ctx.lineTo(px + 8, py); ctx.lineTo(px, py + 8); ctx.lineTo(px - 8, py); ctx.closePath(); ctx.fillStyle = C.ink; ctx.fill(); ctx.strokeStyle = C.surface; ctx.lineWidth = 1.8; ctx.stroke(); }
      if (st.mx !== 'guess' || !m || m.err) return;
      if (st.gk === 'y' && st.gy != null) {
        const gy = v.Y(st.gy);
        if (st.locked) { const yh = v.Y(m.predict(st.q)), ok = A.guessScore(m.predict(st.q), st.gy, Y).ok; ctx.strokeStyle = ok ? C.green : C.rose; ctx.lineWidth = 2.4; ctx.beginPath(); ctx.moveTo(px, gy); ctx.lineTo(px, yh); ctx.stroke(); }
        ctx.beginPath(); ctx.arc(px, gy, 9, 0, 7); ctx.fillStyle = PG.rgba(C.surface, 0.9); ctx.fill(); ctx.strokeStyle = C.purple; ctx.lineWidth = 2.4; ctx.stroke();
        PG.text(ctx, '?', px, gy + 0.5, { C, bold: true, size: 12, align: 'center', color: C.purple });
        PG.text(ctx, 'your guess', px + 13, gy, { C, size: 11, bold: true, halo: true, color: C.purple });
      }
      if (st.gk === 'pt' && st.locked && cache.infl && cache.infl.top >= 0) {
        const t = cache.infl.top, mo = cache.infl.without;
        if (mo && !mo.err) curve(ctx, v, mo.predict, C.rose, 2.2, [6, 4]);
        ctx.beginPath(); ctx.arc(v.X(X[t]), v.Y(Y[t]), 12, 0, 7); ctx.strokeStyle = C.gold; ctx.lineWidth = 3.5; ctx.stroke();
        PG.text(ctx, 'dashed: the fit without the gold-ringed point', v.w - 8, 31, { C, size: 10.5, halo: true, align: 'right', color: C.rose });
        if (st.gpt >= 0 && st.gpt !== t && X[st.gpt] != null) { ctx.beginPath(); ctx.arc(v.X(X[st.gpt]), v.Y(Y[st.gpt]), 11, 0, 7); ctx.strokeStyle = C.ink; ctx.lineWidth = 2; ctx.setLineDash([3, 3]); ctx.stroke(); ctx.setLineDash([]); }
      }
    }

    function panelView(c) { const f = c.fit(); return f; }
    function drawPanel(C) {
      if (!panel || !panel.visible()) return;
      const { ctx, w, h } = panelView(panel);
      ctx.fillStyle = C.surface; ctx.fillRect(0, 0, w, h);
      panel.pv = null;
      const msg = t => PG.text(ctx, t, w / 2, h / 2, { C, align: 'center', size: 12.5, color: C.ink2 });
      const mA = fit.A;
      if (!mA || mA.err) return msg('Add points to fit a model.');
      if (st.panel === 'resid') {
        const slots = st.view === 'one' ? ['A'] : ['A', 'B'], ms = slots.map(s => fit[s]).filter(m => m && !m.err);
        let mx = 0.3; ms.forEach(m => m.resid.forEach(r => (mx = Math.max(mx, Math.abs(r)))));
        const v = PG.view({ x0: BOX.x0, x1: BOX.x1, y0: -mx * 1.15, y1: mx * 1.15 }, w, h, { pad: 8 }); panel.pv = v;
        axes(ctx, v, C, 'x'); ctx.strokeStyle = C.ink2; ctx.beginPath(); ctx.moveTo(0, v.Y(0)); ctx.lineTo(w, v.Y(0)); ctx.stroke();
        if (mA.method === 'huber') { ctx.setLineDash([4, 3]); ctx.strokeStyle = PG.rgba(C.blue, 0.6); for (const sgn of [1, -1]) { ctx.beginPath(); ctx.moveTo(0, v.Y(sgn * mA.epsilon * mA.sigma)); ctx.lineTo(w, v.Y(sgn * mA.epsilon * mA.sigma)); ctx.stroke(); } ctx.setLineDash([]); PG.text(ctx, '±εσ: beyond these lines a residual counts linearly', w - 8, v.Y(mA.epsilon * mA.sigma) - 8, { C, size: 10, align: 'right', halo: true, color: C.blue }); }
        const sel = insp.active(), selP = sel && sel.kind === 'pt' ? sel.id : -1;
        slots.forEach((s, si) => { const m = fit[s]; if (!m || m.err) return; const dx = slots.length > 1 ? (si ? 2.5 : -2.5) : 0, col = slotCol(s, C);
          X.forEach((x, i) => { const px = v.X(x) + dx, py = v.Y(m.resid[i]); ctx.beginPath(); ctx.moveTo(px, v.Y(0)); ctx.lineTo(px, py); ctx.strokeStyle = PG.rgba(col, 0.7); ctx.lineWidth = 1.6; ctx.stroke(); ctx.beginPath(); ctx.arc(px, py, i === selP ? 5.5 : 3.2, 0, 7); ctx.fillStyle = col; ctx.fill(); }); });
        PG.text(ctx, 'Residuals y − ŷ at each x' + (slots.length > 1 ? ' (blue A, orange B)' : '') + (EXT ? ' (rescaled units)' : ''), 10, 13, { C, bold: true, size: 11.5, halo: true, color: C.ink2 });
        return;
      }
      if (st.panel === 'coef') {
        if (PEN[mA.method]) {
          const pth = cache.path; if (!pth || !pth.B[0] || pth.B[0].length !== mA.p) return msg('Computing the path…');
          let lo = 0, hi = 0; pth.B.forEach(b => b.forEach(c => { lo = Math.min(lo, c); hi = Math.max(hi, c); }));
          const pad = 0.08 * (hi - lo || 1), l0 = Math.log10(A.LAM_RANGE[0]), l1 = Math.log10(A.LAM_RANGE[1]);
          const v = PG.view({ x0: l0, x1: l1, y0: lo - pad, y1: hi + pad }, w, h, { pad: 10 }); panel.pv = v;
          ctx.strokeStyle = C.line; ctx.lineWidth = 1; for (let t = Math.ceil(l0); t <= l1; t++) { ctx.beginPath(); ctx.moveTo(v.X(t), 0); ctx.lineTo(v.X(t), h); ctx.stroke(); PG.text(ctx, '10' + (t < 0 ? '⁻' : '') + '⁰¹²³⁴⁵'[Math.abs(t)], v.X(t) + 3, h - 8, { C, size: 10, color: C.ink2 }); }
          ctx.beginPath(); ctx.moveTo(0, v.Y(0)); ctx.lineTo(w, v.Y(0)); ctx.strokeStyle = C.ink2; ctx.stroke();
          const sel = insp.active(), sj = sel && sel.kind === 'coef' ? sel.id : -1;
          for (let j = 0; j < pth.B[0].length; j++) { ctx.beginPath(); pth.lams.forEach((lm, t) => { const px = v.X(Math.log10(lm)), py = v.Y(pth.B[t][j]); t ? ctx.lineTo(px, py) : ctx.moveTo(px, py); }); ctx.strokeStyle = C.P[(j + 2) % 8]; ctx.lineWidth = j === sj ? 3.4 : 1.7; ctx.globalAlpha = sj >= 0 && j !== sj ? 0.45 : 1; ctx.stroke(); ctx.globalAlpha = 1;
            const yl = pth.B[pth.B.length - 1][j]; PG.text(ctx, mA.names[j], v.X(l1) - 4, v.Y(yl), { C, size: 10, align: 'right', halo: true, color: C.P[(j + 2) % 8] }); }
          const lx = v.X(Math.log10(mA.lambda));
          ctx.strokeStyle = C.ink; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(lx, 0); ctx.lineTo(lx, h); ctx.stroke();
          ctx.beginPath(); ctx.arc(lx, 16, 7, 0, 7); ctx.fillStyle = C.ink; ctx.fill();
          PG.text(ctx, `λ = ${mA.lambda.toPrecision(2)} (drag)`, lx + (lx > w * 0.7 ? -12 : 12), 16, { C, size: 11, bold: true, halo: true, align: lx > w * 0.7 ? 'right' : 'left' });
          PG.text(ctx, 'standardized coefficients β against λ  ← less penalty · more penalty →', 10, h - 22, { C, size: 10.5, halo: true, color: C.ink2 });
          return;
        }
        if (mA.kind === 'linear') {
          const k = mA.beta.length, mx = Math.max(1e-9, ...mA.beta.map(Math.abs)), bw = (w - 30) / k, sel = insp.active(), sj = sel && sel.kind === 'coef' ? sel.id : -1;
          const y0 = h / 2; panel.pv = { bars: true, bw, k };
          ctx.strokeStyle = C.ink2; ctx.beginPath(); ctx.moveTo(10, y0); ctx.lineTo(w - 10, y0); ctx.stroke();
          mA.beta.forEach((b, j) => { const hh = (h / 2 - 26) * b / mx; ctx.fillStyle = PG.rgba(C.P[(j + 2) % 8], j === sj ? 1 : 0.8); ctx.fillRect(15 + j * bw + bw * 0.15, Math.min(y0, y0 - hh), bw * 0.7, Math.abs(hh)); PG.text(ctx, mA.names[j], 15 + j * bw + bw / 2, b >= 0 ? y0 + 10 : y0 - 10, { C, size: 10, align: 'center', color: C.ink2 }); });
          PG.text(ctx, `Standardized coefficients of ${A.METHODS[mA.method].name.toLowerCase()} (click a bar). Pick ridge, lasso or elastic net to see a path.`, 10, 13, { C, size: 11, halo: true, color: C.ink2 });
          return;
        }
        return msg(mA.kind === 'knn' ? 'k-NN has no coefficients: it keeps the data and averages neighbors.' : 'A tree has no coefficients: it splits the x axis and predicts a mean per piece.');
      }
      if (st.panel === 'bv') {
        if (!hasTruth()) return msg('The bias–variance experiment needs a true curve: pick a made-up preset.');
        const b = cache.bv && cache.bv.A; if (!b) return msg('Resampling training sets…');
        const tot = b.grid.map((_, j) => b.bias2[j] + b.var[j] + b.noise[j]), bB = cache.bv.B;
        const totB = bB ? bB.grid.map((_, j) => bB.bias2[j] + bB.var[j] + bB.noise[j]) : null;
        const top = Math.max(0.05, ...tot.map(t => Math.min(t, 4)), ...(totB || []).map(t => Math.min(t, 4))) * 1.12;
        const v = PG.view({ x0: BOX.x0, x1: BOX.x1, y0: 0, y1: top }, w, h, { pad: 8 }); panel.pv = v;
        axes(ctx, v, C, 'x');
        const band = (lowF, highF, col) => { ctx.beginPath(); b.grid.forEach((g, j) => ctx.lineTo(v.X(g), v.Y(Math.min(top, highF(j))))); for (let j = b.grid.length - 1; j >= 0; j--) ctx.lineTo(v.X(b.grid[j]), v.Y(Math.min(top, lowF(j)))); ctx.closePath(); ctx.fillStyle = PG.rgba(col, 0.55); ctx.fill(); };
        band(() => 0, j => b.noise[j], C.slate);
        band(j => b.noise[j], j => b.noise[j] + b.bias2[j], C.gold);
        band(j => b.noise[j] + b.bias2[j], j => tot[j], C.purple);
        if (totB) { ctx.beginPath(); totB.forEach((t, j) => (j ? ctx.lineTo(v.X(bB.grid[j]), v.Y(Math.min(top, t))) : ctx.moveTo(v.X(bB.grid[j]), v.Y(Math.min(top, t))))); ctx.strokeStyle = C.orange; ctx.lineWidth = 2.2; ctx.setLineDash([6, 4]); ctx.stroke(); ctx.setLineDash([]); }
        const q = selX(); if (q != null) { ctx.strokeStyle = C.ink; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(v.X(q), 0); ctx.lineTo(v.X(q), h); ctx.stroke(); }
        PG.text(ctx, `Expected test error of A at each x = noise (gray) + bias² (gold) + variance (purple)${totB ? ' · dashed: total for B' : ''} · ${b.R} training sets`, 10, 13, { C, size: 10.5, bold: true, halo: true, color: C.ink2 });
        return;
      }
      if (st.panel === 'cx') {
        const cx = cache.cx; if (!cx) return msg('Computing…');
        const ext = !hasTruth(), rows = cx.rows, vals = [].concat(...rows.map(r => [r.train, r.cv].concat(ext ? [] : [r.test]))).filter(v => isFinite(v) && v > 0);
        if (!vals.length) return msg('Not enough points.');
        const lo = Math.log10(Math.max(1e-6, Math.min(...vals))), hi = Math.log10(Math.min(1e3, Math.max(...vals)));
        const v = PG.view({ x0: -0.5, x1: rows.length - 0.5, y0: lo - 0.1, y1: hi + 0.15 }, w, h, { pad: 12 }); panel.pv = v;
        rows.forEach((r, t) => { if (rows.length <= 20 || t % 2 === 0) PG.text(ctx, String(r.v), v.X(t), h - 8, { C, size: 10, align: 'center', color: C.ink2 }); });
        const cur = rows.findIndex(r => r.v === st.hp.A[cx.spec.key]);
        if (cur >= 0) { ctx.fillStyle = PG.rgba(C.blue, 0.1); ctx.fillRect(v.X(cur - 0.5), 0, v.X(1) - v.X(0), h); }
        const sel = insp.active(); if (sel && sel.kind === 'cx') { const t = rows.findIndex(r => r.v === sel.id); if (t >= 0) { ctx.strokeStyle = C.ink; ctx.lineWidth = 1.4; ctx.beginPath(); ctx.moveTo(v.X(t), 0); ctx.lineTo(v.X(t), h); ctx.stroke(); } }
        const line = (key, col, lab, i) => { ctx.beginPath(); let on = false; rows.forEach((r, t) => { const val = r[key]; if (!(val > 0)) { on = false; return; } const py = v.Y(Math.min(hi + 0.15, Math.log10(val))); on ? ctx.lineTo(v.X(t), py) : ctx.moveTo(v.X(t), py); on = true; }); ctx.strokeStyle = col; ctx.lineWidth = 2.4; ctx.stroke(); rows.forEach((r, t) => { if (r[key] > 0) { ctx.beginPath(); ctx.arc(v.X(t), v.Y(Math.min(hi + 0.15, Math.log10(r[key]))), 2.6, 0, 7); ctx.fillStyle = col; ctx.fill(); } }); PG.text(ctx, lab, 10 + i * 110, 13, { C, size: 11, bold: true, halo: true, color: col }); };
        line('train', C.blue, '● training', 0); line('cv', C.purple, '● 5-fold CV', 1); if (!ext) line('test', C.green, '● fresh test', 2);
        PG.text(ctx, `MSE (log scale) against ${cx.spec.label}${cx.spec.key === 'k' ? ' (smaller k = more flexible, to the right)' : ''} · click to use`, w - 8, h - 22, { C, size: 10.5, align: 'right', halo: true, color: C.ink2 });
      }
    }
    function draw() { const C = PG.col(); mains.forEach(o => { if (o.c.visible()) drawMain(o, C); }); drawPanel(C); }
    let dsoon = 0; const drawSoon = () => { cancelAnimationFrame(dsoon); dsoon = requestAnimationFrame(draw); };

    /* ---------- pointer ---------- */
    let dragQ = false, dragG = false, msoon = 0;
    function attachMain(o) {
      const el = o.c.el;
      const near = (p, rad) => { const v = o.v; if (!v) return -1; let b = -1, bd = rad; X.forEach((x, i) => { const d = Math.hypot(v.X(x) - p.x, v.Y(Y[i]) - p.y); if (d < bd) { bd = d; b = i; } }); return b; };
      const dataAt = p => { const v = o.v; return v ? [M.clamp(v.ix(p.x), -1, 1), M.clamp(v.iy(p.y), BOX.y0 + 0.05, BOX.y1 - 0.05)] : [0, 0]; };
      const qsel = x => ({ kind: 'q', id: x.toFixed(3), x });
      const placeGuess = (p, live) => { const d = dataAt(p); if (st.locked) { resetGuess(); insp.pin(null); } st.q = d[0]; st.gy = d[1]; if (live) { cancelAnimationFrame(msoon); msoon = requestAnimationFrame(() => { draw(); renderMix(); }); } else { draw(); renderMix(); insp.refresh(); } };
      o.off = PG.pointer(el, {
        down: p => {
          if (st.mode !== 'inspect') return false;
          const i = near(p, 11);
          if (mixOn()) {   // in a mode: a point drags the point; anywhere else moves ◆ (or places the guess)
            if (st.mx === 'guess' && st.gk === 'pt') { if (st.locked && i >= 0) { dragI = i; return true; } return false; }
            if (st.mx === 'guess' && !st.locked) { dragG = true; placeGuess(p, true); return true; }   // before the reveal, a press anywhere places the guess
            if (i >= 0) { dragI = i; return true; }
            if (st.mx === 'guess') { dragG = true; placeGuess(p, true); return true; }
            dragQ = true; moveQ(dataAt(p)[0], true); return true;
          }
          if (i < 0) return false; dragI = i; return true;
        },
        drag: p => {
          if (dragQ) { moveQ(dataAt(p)[0], true); return; }
          if (dragG) { placeGuess(p, true); return; }
          if (dragI < 0) return; dragging = true; const d = dataAt(p); X[dragI] = d[0]; Y[dragI] = d[1]; SRC[dragI] = -1; dirty(); refitSoon();
        },
        up: p => {
          if (dragQ) { dragQ = false; moveQ(st.q); return; }
          if (dragG) { dragG = false; placeGuess(p); return; }
          if (dragging) { dragging = false; const i = dragI; dragI = -1; refit(); if (!mixOn()) insp.pin({ kind: 'pt', id: i }); draw(); } dragI = -1;
        },
        click: p => {
          const d = dataAt(p);
          if (st.mode === 'inspect' && mixOn()) {
            if (st.mx === 'guess') { if (st.gk === 'pt' && !st.locked) { const i = near(p, 13); if (i >= 0) pickPoint(i); } return; }
            const i = near(p, 10); if (i >= 0) moveQ(X[i]); return;
          }
          if (st.mode === 'inspect') { const i = near(p, 10); insp.toggle(i >= 0 ? { kind: 'pt', id: i } : qsel(d[0])); draw(); }
          else if (st.mode === 'erase') { const i = near(p, 13); if (i >= 0) { X.splice(i, 1); Y.splice(i, 1); SRC.splice(i, 1); insp.pin(null); dirty(); refit(); } }
          else { X.push(d[0]); Y.push(d[1]); SRC.push(-1); dirty(); refit(); }
        },
        hover: p => {
          if (st.mode !== 'inspect') { el.style.cursor = st.mode === 'add' ? 'copy' : 'pointer'; return; }
          const i = near(p, 10);
          if (mixOn()) { el.style.cursor = st.mx === 'guess' && st.gk === 'pt' ? (i >= 0 ? 'pointer' : 'default') : i >= 0 ? 'grab' : 'crosshair'; return; }
          el.style.cursor = i >= 0 ? 'grab' : 'crosshair'; insp.hover(i >= 0 ? { kind: 'pt', id: i } : qsel(dataAt(p)[0])); if (!insp.pinned) drawSoon();
        },
        leave: () => { if (mixOn()) return; insp.hover(null); drawSoon(); }
      });
      el.addEventListener('keydown', e => {
        const s = insp.pinned, d = e.key === 'ArrowLeft' ? -0.05 : e.key === 'ArrowRight' ? 0.05 : 0;
        if (mixOn()) {
          const u = e.key === 'ArrowUp' ? 0.05 : e.key === 'ArrowDown' ? -0.05 : 0;
          if (d && !(st.mx === 'guess' && st.gk === 'pt')) { e.preventDefault(); if (st.mx === 'guess' && st.locked) resetGuess(); moveQ(+(st.q + d).toFixed(3)); }
          else if (u && st.mx === 'guess' && st.gk === 'y') { e.preventDefault(); if (st.locked) resetGuess(); st.gy = M.clamp((st.gy == null ? 0 : st.gy) + u, BOX.y0 + 0.05, BOX.y1 - 0.05); draw(); renderMix(); }
          else if ((e.key === 'Enter' || e.key === ' ') && st.mx === 'guess' && st.gk === 'y') { e.preventDefault(); lockIn(); }
          return;
        }
        if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); insp.pin(qsel(0)); draw(); }
        else if (d) { e.preventDefault(); const x0 = s && s.kind === 'q' ? s.x : s && s.kind === 'pt' && X[s.id] != null ? X[s.id] : 0; insp.pin(qsel(M.clamp(+(x0 + d).toFixed(3), -1, 1))); draw(); }
      });
    }
    let lamDrag = false;
    function setLambda(lam) {
      lam = +M.clamp(lam, A.LAM_RANGE[0], A.LAM_RANGE[1]).toPrecision(2); st.hp.A.lambda = lam;
      if (ctl.A.lambda) ctl.A.lambda.set(lam, true); refitSoon();
    }
    function attachPanel() {
      const el = panel.el;
      const xAt = p => (panel.pv && panel.pv.ix ? panel.pv.ix(p.x) : null);
      panel.off = PG.pointer(el, {
        down: p => { if (st.panel === 'coef' && PEN[st.hp.A.method] && panel.pv && panel.pv.ix) { const lx = panel.pv.X(Math.log10(st.hp.A.lambda)); if (Math.abs(p.x - lx) < 12) { lamDrag = true; return true; } } return false; },
        drag: p => { if (lamDrag) setLambda(Math.pow(10, xAt(p))); },
        up: () => { lamDrag = false; refit(); },
        click: p => {
          const v = panel.pv; if (!v) return;
          if (st.panel === 'resid' || st.panel === 'bv') {
            if (st.panel === 'resid') { const m = fit.A; let b = -1, bd = 10; if (m && !m.err) X.forEach((x, i) => { const d = Math.hypot(v.X(x) - p.x, v.Y(m.resid[i]) - p.y); if (d < bd) { bd = d; b = i; } }); if (b >= 0) { insp.toggle({ kind: 'pt', id: b }); draw(); return; } }
            const x = M.clamp(v.ix(p.x), -1, 1); insp.toggle({ kind: 'q', id: x.toFixed(3), x }); draw();
          } else if (st.panel === 'coef') {
            if (v.bars) { const j = Math.floor((p.x - 15) / v.bw); if (j >= 0 && j < v.k) { insp.toggle({ kind: 'coef', id: j }); draw(); } return; }
            const pth = cache.path; if (!pth) return;
            const lg = v.ix(p.x); let t = 0; pth.lams.forEach((lm, i) => { if (Math.abs(Math.log10(lm) - lg) < Math.abs(Math.log10(pth.lams[t]) - lg)) t = i; });
            let bj = -1, bd = 14; pth.B[t].forEach((c, j) => { const d = Math.abs(v.Y(c) - p.y); if (d < bd) { bd = d; bj = j; } });
            if (bj >= 0) { insp.toggle({ kind: 'coef', id: bj }); draw(); } else setLambda(Math.pow(10, lg));
          } else if (st.panel === 'cx' && cache.cx) {
            const t = Math.round(v.ix(p.x)), r = cache.cx.rows[t]; if (!r) return;
            st.hp.A[cache.cx.spec.key] = r.v; const s = ctl.A[cache.cx.spec.key]; if (s) s.set(r.v, true);
            refit(); insp.pin({ kind: 'cx', id: r.v }); draw();
          }
        },
        hover: p => { const v = panel.pv; if (!v || !v.ix) return; if (st.panel === 'coef' && PEN[st.hp.A.method]) el.style.cursor = Math.abs(p.x - v.X(Math.log10(st.hp.A.lambda))) < 12 ? 'ew-resize' : 'pointer'; else el.style.cursor = 'pointer'; if (st.panel === 'bv') { const x = M.clamp(v.ix(p.x), -1, 1); insp.hover({ kind: 'q', id: x.toFixed(2), x }); if (!insp.pinned) drawSoon(); } },
        leave: () => { if (st.panel === 'bv') { insp.hover(null); drawSoon(); } }
      });
    }

    /* ---------- the modes: ◆, the panel, the replay, the guess, the showdown ---------- */
    let storyT = 0, errs = null, errT = 0;
    // move ◆; while dragging, repaint the plot and the panel each frame and leave the Inspector's math for the release
    function moveQ(x, live) {
      st.q = M.clamp(x, -1, 1); stopStory(); st.rev = -1;
      if (insp.pinned) insp.pin(null);
      if (live) { cancelAnimationFrame(msoon); msoon = requestAnimationFrame(() => { draw(); renderMix(); }); return; }
      draw(); renderMix(); insp.refresh();
    }
    function stopStory() { clearInterval(storyT); storyT = 0; }
    function resetGuess() { st.locked = false; st.gy = null; st.gpt = -1; }
    const boxSel = id => { const b = id.startsWith('B|'); return { kind: 'box', slot: b ? 'B' : 'A', id: b ? id.slice(2) : id }; };
    const vctx = slot => { const s = insp.active(); return { sel: s && s.kind === 'box' && (s.slot || 'A') === slot ? (slot === 'B' ? 'B|' : '') + s.id : null, prefix: slot === 'B' ? 'B|' : '' }; };
    const head = (t, extra) => `<p class="pg-dh">${t}${extra ? ` <span>· ${extra}</span>` : ''}</p>`;
    const SEP = '<div class="rg-sep"></div>';
    function computeErrs() {
      errs = {};
      for (const s of ['A', 'B']) {
        const m = fit[s]; if (!m || m.err) { errs[s] = null; continue; }
        const ts = getTest(), ay = EXT && isExt(st.preset) ? EXT.built.axes[1] : null, u = v => (ay ? v / (ay.a * ay.a) : v);   // a table: in its y column's units
        errs[s] = { train: u(A.mse(m, X, Y)), cv: X.length >= 5 ? u(A.cvMSE(X, Y, Object.assign({}, st.hp[s], { maxIt: 400, tol: 1e-8 }), 5, 5)) : NaN, test: hasTruth() ? A.mse(m, ts.x, ts.y) : NaN };
      }
    }
    // the two models' errors side by side: training, five-fold cross-validation, fresh test points
    function errChart() {
      const { lab, svg } = PG.dg({}), K = [['train', 'training MSE'], ['cv', '5-fold CV MSE'], ['test', 'fresh test MSE']];
      const vals = errs ? [].concat(...['A', 'B'].map(s => (errs[s] ? K.map(k => errs[s][k[0]]) : []))).filter(v => isFinite(v)) : [];
      const top = Math.max(1e-9, ...vals), X0 = 170, X1 = 560, sel = insp.active(), on = k => sel && sel.kind === 'box' && sel.id === 'e-' + k;
      let h = '';
      K.forEach(([k, name], r) => {
        const y = 6 + r * 50;
        h += `<g class="rg-w${on(k) ? ' on' : ''}" data-id="e-${k}"><rect class="bg" x="0" y="${y - 3}" width="640" height="46"/><text class="pg-lb" x="${X0 - 10}" y="${y + 22}" text-anchor="end">${name}</text>`;
        ['A', 'B'].forEach((s, i) => {
          const v = errs && errs[s] ? errs[s][k] : NaN, w = isFinite(v) ? Math.max(1.5, (X1 - X0) * v / top) : 0;
          h += `<rect x="${X0}" y="${y + i * 20}" width="${w.toFixed(1)}" height="16" rx="2" style="fill:var(--p-${s === 'A' ? 'blue' : 'orange'})"/>` + lab(X0 + w + 5, y + i * 20 + 12, `${s}: ${!errs ? '…' : isFinite(v) ? F(v, 4) : k === 'test' ? 'no true curve' : 'n/a'}`, 's', 'start');
        });
        h += '</g>';
      });
      return svg(156, h, 'Errors of model A and model B');
    }
    // influence of every point (computed once per data and model; not while dragging)
    function influenceNow() {
      if (dragging || X.length < 3 || !fit.A || fit.A.err) return null;
      const key = keyOf(st.hp.A, dataVer + ':' + X.length);
      if (!cache.infl || cache.infl.key !== key) {
        const p = Object.assign({}, st.hp.A, { maxIt: st.hp.A.method === 'lasso' || st.hp.A.method === 'enet' ? 3000 : 400, tol: 1e-9 }), v = A.influence(X, Y, p);
        let top = -1; v.forEach((s, i) => { if (isFinite(s) && (top < 0 || s > v[top])) top = i; });
        const without = top >= 0 ? fitOne(st.hp.A, X.filter((_, j) => j !== top), Y.filter((_, j) => j !== top), true) : null;
        cache.infl = { key, v, top, without, order: v.map((s, i) => [s, i]).filter(t => isFinite(t[0])).sort((a, b) => b[0] - a[0]).map(t => t[1]) };
      }
      return cache.infl;
    }
    function inflBars(inf, guess) {
      const { lab, svg } = PG.dg({}), sel = insp.active(), R = Math.min(7, X.length), RH = 21, X0 = 200, X1 = 560, mx = Math.max(1e-12, inf.v[inf.top] || 0);
      const rows = inf.order.slice(0, R - 1); if (guess >= 0 && !rows.includes(guess)) rows.push(guess); else if (inf.order.length >= R) rows.push(inf.order[R - 1]);
      let h = lab(10, 14, 'influence I = mean squared change of the fitted values without the point', 'h', 'start');
      rows.forEach((i, r) => {
        const y = 22 + r * RH, w = Math.max(1.5, (X1 - X0) * inf.v[i] / mx), rank = inf.order.indexOf(i) + 1;
        h += `<g class="rg-w${sel && sel.kind === 'box' && sel.id === 'i' + i ? ' on' : ''}" data-id="i${i}"><rect class="bg" x="0" y="${y - 2}" width="640" height="${RH}"/><text class="pg-lb s" x="${X0 - 8}" y="${y + 12}" text-anchor="end">${rank}. #${i} (x = ${F(X[i], 2)})${i === guess ? ' · your pick' : ''}</text>`
          + `<rect x="${X0}" y="${y + 2}" width="${w.toFixed(1)}" height="${RH - 7}" rx="2" style="fill:var(--p-${i === inf.top ? 'gold' : i === guess ? 'purple' : 'slate'})"/>` + lab(X0 + w + 4, y + 12, F(inf.v[i], 4), 's', 'start') + '</g>';
      });
      return svg(26 + R * RH, h, 'The most influential points');
    }
    function renderMix() {
      if (!diag || !mixOn()) return;
      const m = fit.A, about = MIXES.find(x => x[0] === st.mx)[2], C = PG.col();
      let h = `<p class="pg-hint">${about}</p>`;
      if (!m || m.err) { diag.innerHTML = h + `<p class="pg-empty">${esc(m ? m.err : 'Add points.')}</p>`; return; }
      const cA = vctx('A'), name = A.METHODS[m.method].name, yh = m.predict(st.q);
      const why = cc => head(`Block diagram · <b>${esc(short(st.hp.A))}</b>`, 'click any box') + diagram(m, st.q, cc) + SEP + head(`Why ŷ = ${F(yh, 3)} · the prediction adds up`, 'click a bar') + waterfall(m, st.q, cc);
      if (st.mx === 'detective') h += why(cA);
      else if (st.mx === 'steps') {
        const s = seq(m, st.q); cA.dim = new Set(s.slice(st.rev + 1));
        h += `<div class="rg-bar2"><button type="button" class="btn primary" data-act="play">${storyT ? 'Pause' : 'Replay'}</button><button type="button" class="btn" data-act="back">‹ Step</button><button type="button" class="btn" data-act="fwd">Step ›</button><button type="button" class="btn" data-act="reset">Reset</button><span>step ${Math.max(0, st.rev + 1)} of ${s.length}</span></div>`;
        h += why(cA);
      } else if (st.mx === 'showdown') {
        const b = fit.B;
        if (!b || b.err) h += `<p class="pg-empty">Model B: ${esc(b ? b.err : 'not fitted')}</p>`;
        else {
          const yb = b.predict(st.q), g = A.gap(m, b), cB = vctx('B');
          h += `<div class="pg-verdict rg-verdict" style="--c:${C.purple}">At ◆ (x = ${F(st.q, 2)}): A says ${F(yh, 3)}, B says ${F(yb, 3)}, a gap of ${F(Math.abs(yh - yb), 3)}. Over the whole x range the curves are ${F(g.mean, 3)} apart on average and ${F(g.max, 3)} apart at most (at x = ${F(g.at, 2)}).</div>`;
          h += head('Errors', 'lower is better · click a row') + errChart() + SEP;
          h += head(`A · <b>${esc(short(st.hp.A))}</b>`, 'the prediction at ◆ adds up') + waterfall(m, st.q, cA) + head(`B · <b>${esc(short(st.hp.B))}</b>`, 'the prediction at ◆ adds up') + waterfall(b, st.q, cB);
        }
      } else if (st.mx === 'guess') {
        h += `<div class="rg-bar2"><span>Guess</span><button type="button" class="btn" data-act="gk-y" aria-pressed="${st.gk === 'y'}">ŷ at ◆</button><button type="button" class="btn" data-act="gk-pt" aria-pressed="${st.gk === 'pt'}">The most influential point</button></div>`;
        const score = `Your score so far: ${st.score[0]} of ${st.score[1]}.`;
        if (st.gk === 'y') {
          const g = st.gy == null ? yh : st.gy, sc = A.guessScore(yh, g, Y);
          const verdict = `<div class="pg-verdict rg-verdict" style="--c:${sc.ok ? C.green : C.rose}">${sc.ok ? 'Right' : 'Not this time'}: you said ${F(g, 3)}; ${esc(name.toLowerCase())} says ŷ = ${F(yh, 3)} at x = ${F(st.q, 2)}. Off by ${F(sc.err, 3)}; within ${F(sc.tol, 3)} counts as right. ${score}</div>`;
          if (!st.locked) h += `<div class="pg-gwrap"><div class="pg-ghide" aria-hidden="true" inert>${verdict}${why(cA)}</div><div class="pg-guess"><p class="pg-dh">Guess first</p><p class="pg-gq">Where does the fitted curve of ${esc(name.toLowerCase())} pass at ◆?</p><p>Click or drag on the plot to put your guess where you think it passes (the arrow keys work too), then lock it in.</p><p>${st.gy != null ? `Your guess: ŷ ≈ ${F(st.gy, 3)} at x = ${F(st.q, 2)}.` : 'No guess yet.'}</p><button type="button" class="btn" data-act="lock"${st.gy == null ? ' disabled' : ''}>Lock in</button><p class="pg-note" style="margin-top:.8em">${score} Hard places: far from the data, near a jump, at the edges.</p></div></div>`;
          else h += `<div class="pg-gwrap">${verdict}${why(cA)}</div>`;
        } else {
          const inf = influenceNow() || (cache.infl && cache.infl.v.length === X.length ? cache.infl : null);   // while dragging: the last one, so the height holds
          if (!inf || inf.top < 0) h += `<p class="pg-empty">${X.length < 3 ? 'Add at least three points.' : 'Computing…'}</p>`;
          else {
            const gp = st.gpt >= 0 ? st.gpt : inf.top, rank = inf.order.indexOf(gp) + 1;
            const verdict = `<div class="pg-verdict rg-verdict" style="--c:${gp === inf.top ? C.green : C.rose}">${gp === inf.top ? 'Right' : 'Not this time'}: the point that moves the fit most is #${inf.top} (gold ring, I = ${F(inf.v[inf.top], 4)}). Yours, #${gp}, ranks ${rank} of ${inf.order.length}. ${score}</div>`;
            const body2 = head(`Influence of each point · <b>${esc(short(st.hp.A))}</b>`, 'click a bar') + inflBars(inf, st.locked ? st.gpt : -1) + `<p class="pg-note">The dashed curve on the plot is the fit without the gold-ringed point. A point far out on x (high leverage) with a large residual usually wins.</p>`;
            if (!st.locked) h += `<div class="pg-gwrap"><div class="pg-ghide" aria-hidden="true" inert>${verdict}${body2}</div><div class="pg-guess"><p class="pg-dh">Guess first</p><p class="pg-gq">Which point, if you removed it, would move the ${esc(name.toLowerCase())} fit the most?</p><p>Click that point on the plot.</p><p class="pg-note" style="margin-top:.8em">${score}</p></div></div>`;
            else h += `<div class="pg-gwrap">${verdict}${body2}</div>`;
          }
        }
      }
      diag.innerHTML = h;
    }
    function lockIn() {
      const m = fit.A; if (!m || m.err || st.gy == null || st.locked) return;
      st.locked = true; st.score[1]++; if (A.guessScore(m.predict(st.q), st.gy, Y).ok) st.score[0]++;
      draw(); renderMix(); insp.refresh();
    }
    function pickPoint(i) {
      const inf = influenceNow(); if (!inf || inf.top < 0) return;
      st.gpt = i; st.locked = true; st.score[1]++; if (i === inf.top) st.score[0]++;
      draw(); renderMix(); insp.refresh();
    }
    function boxClick(id) {
      if (st.mx === 'guess' && !st.locked) return;
      const b = boxSel(id);
      const m = fit[b.slot];
      if (st.mx === 'steps' && m && !m.err) { stopStory(); const i = seq(m, st.q).indexOf(b.id); if (i >= 0) st.rev = i; draw(); }
      insp.toggle(b); renderMix();
    }
    // the panel's buttons: the replay, the guess kind, lock in
    function panelAct(e) {
      const a = e.target.closest('[data-act]'); if (!a || !diag.contains(a)) return;
      const act = a.dataset.act;
      if (act === 'lock') { lockIn(); return; }
      if (act === 'gk-y' || act === 'gk-pt') { const k = act.slice(3); if (k !== st.gk) { st.gk = k; resetGuess(); insp.pin(null); save(); draw(); renderMix(); insp.refresh(); } return; }
      story(act);
    }
    function story(act) {
      const m = fit.A; if (!m || m.err) return;
      const s = seq(m, st.q), show = () => { if (st.rev >= 0) insp.pin({ kind: 'box', slot: 'A', id: s[st.rev] }); else insp.pin(null); renderMix(); draw(); };
      if (act === 'play') {
        if (storyT) { stopStory(); renderMix(); return; }
        if (st.rev >= s.length - 1) st.rev = -1;
        if (PG.reduced()) { st.rev = s.length - 1; show(); return; }
        storyT = setInterval(() => { if (!diag || !diag.isConnected || !diag.offsetParent) { stopStory(); return; } st.rev++; show(); if (st.rev >= s.length - 1) { stopStory(); renderMix(); } }, 900);
        st.rev++; show(); return;
      }
      stopStory();
      if (act === 'reset') st.rev = -1;
      if (act === 'fwd') st.rev = Math.min(s.length - 1, st.rev + 1);
      if (act === 'back') st.rev = Math.max(-1, st.rev - 1);
      show();
    }

    /* ---------- Inspector ---------- */
    const dot = (s, C, t) => `<span class="rg-dot" style="--c:${slotCol(s, C)}">${t}</span>`;
    function objective(h, m) {
      const feat = h.basis === 'rbf' ? `\\phi_k(x)=e^{-(x-c_k)^2/(2s^2)},\\ s=${T.n(h.width, 2)}` : `\\phi_j(x)=x^j,\\ j=1,\\dots,${h.degree}`;
      const featP = `<p>Features: ${h.basis === 'rbf' ? `${h.centers} radial basis functions (RBFs), bumps centered evenly on [−1, 1]` : `the powers of x up to degree ${h.degree}`}, each standardized to \\(z_j\\) (mean 0, variance 1 over the training points).</p>`;
      const C = {
        ols: { body: '<p>Least squares picks the curve with the smallest sum of squared residuals. Every point pulls on it, and a point far out on the x axis (high leverage) pulls hardest. Point size shows leverage; a red ring marks a large Cook\'s distance, the change in the fit when that point is left out.</p>' + featP,
          tex: ['\\min_{b,\\beta}\\ \\lVert y-b-Z\\beta\\rVert^2', feat] },
        ridge: { body: `<p>Ridge adds a penalty on the size of the coefficients. It shrinks them all toward zero smoothly; none becomes exactly zero. Here λ = ${T.n(h.lambda, 4)} (this lab's scaling: scikit-learn's Ridge alpha equals n·λ).</p>` + featP,
          tex: ['\\min_{b,\\beta}\\ \\tfrac{1}{2n}\\lVert y-b-Z\\beta\\rVert^2+\\tfrac{\\lambda}{2}\\lVert\\beta\\rVert_2^2', '\\hat\\beta=(Z^\\top Z+n\\lambda I)^{-1}Z^\\top(y-\\bar y)'] },
        lasso: { body: `<p>The lasso penalizes the sum of absolute values. Its corners set some coefficients exactly to zero, so it also selects features${m && m.method === h.method ? ` (${m.nonzero} of ${m.p} are nonzero now)` : ''}. It is fitted by coordinate descent: each coefficient in turn is soft-thresholded.</p>` + featP,
          tex: ['\\min_{b,\\beta}\\ \\tfrac{1}{2n}\\lVert y-b-Z\\beta\\rVert^2+\\lambda\\lVert\\beta\\rVert_1', '\\beta_j\\leftarrow \\frac{S\\big(\\tfrac1n z_j^\\top r_{(j)},\\ \\lambda\\big)}{\\tfrac1n z_j^\\top z_j},\\quad S(u,t)=\\mathrm{sign}(u)\\max(|u|-t,0)'] },
        enet: { body: `<p>The elastic net mixes both penalties: the L1 share ρ = ${T.n(h.rho, 2)} sets coefficients to zero, the L2 share keeps groups of correlated features together. scikit-learn's ElasticNet(alpha = λ, l1_ratio = ρ) solves the same problem.</p>` + featP,
          tex: ['\\min_{b,\\beta}\\ \\tfrac{1}{2n}\\lVert y-b-Z\\beta\\rVert^2+\\lambda\\Big(\\rho\\lVert\\beta\\rVert_1+\\tfrac{1-\\rho}{2}\\lVert\\beta\\rVert_2^2\\Big)'] },
        huber: { body: `<p>Huber regression squares small residuals and counts large ones only linearly, so outliers pull less. The scale σ is fitted jointly, so "large" means larger than εσ. It is solved by iteratively reweighted least squares: each point gets the weight min(1, εσ/|r|), then σ is updated, until nothing changes${m && m.method === 'huber' ? ` (${m.iters} rounds, σ = ${F(m.sigma, 3)})` : ''}.</p>` + featP,
          tex: ['\\min_{b,\\beta,\\sigma}\\ n\\sigma+\\sum_i \\sigma H_\\varepsilon\\!\\Big(\\frac{r_i}{\\sigma}\\Big)+\\alpha\\lVert\\beta\\rVert^2', 'H_\\varepsilon(u)=\\begin{cases}u^2 & |u|\\le\\varepsilon\\\\ 2\\varepsilon|u|-\\varepsilon^2 & |u|>\\varepsilon\\end{cases}'] },
        knn: { body: `<p>k-nearest-neighbor (k-NN) regression keeps all the points. To predict at x it averages the y values of the k = ${h.k} closest training points${h.weights === 'distance' ? ', each weighted by 1 / distance' : ''}. Small k follows the noise (low bias, high variance); large k flattens the curve.</p>`,
          tex: h.weights === 'distance' ? '\\hat y(x)=\\frac{\\sum_{i\\in N_k(x)} y_i/d_i}{\\sum_{i\\in N_k(x)}1/d_i}' : '\\hat y(x)=\\frac1k\\sum_{i\\in N_k(x)}y_i' },
        tree: { body: `<p>A regression tree cuts the x axis into pieces and predicts the mean y of each piece. Each cut is the threshold that lowers the sum of squared errors (SSE) the most (the classification and regression trees algorithm, CART). Depth ${h.maxDepth} allows up to ${2 ** h.maxDepth} pieces${m && m.kind === 'tree' ? `; this tree has ${m.leaves.length}` : ''}.</p>`,
          tex: ['\\text{cut } t^*=\\arg\\min_t\\ \\mathrm{SSE}(x\\le t)+\\mathrm{SSE}(x>t)', '\\hat y(x)=\\bar y_{\\text{leaf}(x)}'] }
      }[h.method];
      return C;
    }
    // where a point or a place is in the table's own columns (the math uses the rescaled numbers)
    function tableNote(x, yv, i, what) {
      if (!EXT) return '';
      const ax = EXT.built.axes, r = i != null && i >= 0 ? SRC[i] : -1;
      return `<b>In the table${r >= 0 ? `, data row ${r + 1}` : i != null ? ' (a point you added or moved)' : ''}:</b> ${esc(ax[0].name)} = ${tick(ax[0], x)}, ${what || esc(ax[1].name)} ${what ? '' : '= '}${tick(ax[1], yv)}. The math uses the rescaled x and y.`;
    }
    function extAbout() {
      if (!EXT) return '';
      const b = EXT.built, ax = b.axes, s = SAMPLES.find(x => x.id === EXT.meta.sample);
      const sig = v => { const t = +v.toPrecision(4); return Math.abs(t) >= 1e5 || (t !== 0 && Math.abs(t) < 1e-3) ? T.n(t, 4) : String(t); };
      const lin = (j, n) => `\\(${n}=${sig(ax[j].a)}\\,v${ax[j].b < 0 ? '-' : '+'}${sig(Math.abs(ax[j].b))}\\)`;
      let h = `<p><b>Your data.</b> ${esc(EXT.meta.name)}: x is ${esc(ax[0].name)} and y is ${esc(ax[1].name)}, each rescaled so the points fill [−0.9, 0.9]: ${lin(0, 'x')} and ${lin(1, 'y')}, where v is the value in the table. Every number in the math is in these rescaled units.</p>`;
      if (b.pca) h += `<p>PC1 is the direction along which the other standardized columns vary most. It leans most on ${b.pca.W[0].map((w, j) => [w, b.pca.names[j]]).sort((p, q) => Math.abs(q[0]) - Math.abs(p[0])).slice(0, 3).map(t => `${esc(t[1])} (${F(t[0], 2)})`).join(', ')}.</p>`;
      if (b.notes.length) h += `<p>${b.notes.map(esc).join(' ')}</p>`;
      if (s) h += `<p class="rg-cite">${s.cite}</p>`;
      return h;
    }
    function explainPoint(i, s, m, C) {
      const r = Y[i] - m.fitted[i], out = { body: `<p>${st.view === 'one' ? '' : dot(s, C, s + ' · ') }<b>${A.METHODS[m.method].name}</b>: ŷ = ${F(m.fitted[i], 3)}, residual r = y − ŷ = ${F(Y[i], 3)} − ${F(m.fitted[i], 3)} = <b>${F(r, 3)}</b>.</p>`, tex: [], rows: [] };
      if (m.lev && (m.method === 'ols' || m.method === 'ridge')) {
        const h = m.lev[i];
        out.body += `<p>Leverage measures how far this x sits from the others in feature space; it is the weight of y<sub>i</sub> in its own prediction. Leverages add up to the effective degrees of freedom (${F(m.df, 2)}); the average is ${F(m.df / X.length, 3)}.</p>`;
        out.tex.push(`h_{ii}=\\tfrac1n+z_i^\\top(Z^\\top Z${m.method === 'ridge' ? '+n\\lambda I' : ''})^{-1}z_i=${T.n(1 / X.length, 3)}+${T.n(h - 1 / X.length, 3)}=${T.n(h, 3)}`);
        if (m.cook) {
          const D = m.cook[i], cut = 4 / X.length;
          out.tex.push(`D_i=\\frac{r_i^2}{p\\,s^2}\\cdot\\frac{h_{ii}}{(1-h_{ii})^2}=\\frac{(${T.n(r, 3)})^2}{${m.pp}\\times ${T.n(m.s2, 4)}}\\cdot\\frac{${T.n(h, 3)}}{(1-${T.n(h, 3)})^2}=${T.n(D, 3)}`);
          out.body += `<p>Cook's distance D combines the residual and the leverage: how much all fitted values move if this point is dropped. Here p = ${m.pp} parameters and s² = (residual sum of squares)/(n − p) = ${F(m.s2, 4)}. ${D > cut ? `D is above the rule of thumb 4/n = ${F(cut, 3)}: an influential point.` : `D is below the rule of thumb 4/n = ${F(cut, 3)}.`}</p>`;
        }
      }
      if (m.method === 'huber') { const wgt = m.weights[i]; out.tex.push(`w_i=\\min\\Big(1,\\frac{\\varepsilon\\sigma}{|r_i|}\\Big)=\\min\\Big(1,\\frac{${T.n(m.epsilon, 2)}\\times${T.n(m.sigma, 3)}}{${T.n(Math.abs(r), 3)}}\\Big)=${T.n(wgt, 3)}`); out.body += `<p>${wgt < 1 ? `|r| is larger than εσ = ${F(m.epsilon * m.sigma, 3)}, so this point counts only ${F(100 * wgt, 0)}% in the last weighted least-squares solve: an outlier for Huber.` : `|r| ≤ εσ = ${F(m.epsilon * m.sigma, 3)}: the point counts fully (squared loss).`}</p>`; }
      if (m.kind === 'knn') { const users = X.filter((x, j) => j !== i && m.neighbors(x).some(t => t.i === i)).length; out.body += `<p>Its own prediction averages it with its ${m.k - 1} nearest neighbors${m.k === 1 ? ' (with k = 1 the residual is always 0: memorization)' : ''}. It is among the k neighbors of ${users} other training points.</p>`; }
      if (m.kind === 'tree') { const lf = m.leafOf(X[i]); out.body += `<p>It falls in the leaf for ${F(Math.max(-1, lf.lo), 2)} < x ≤ ${F(Math.min(1, lf.hi), 2)} with ${lf.n} points; the leaf predicts their mean ${F(lf.value, 3)}.</p>`; }
      // leave this point out: refit and compare
      if (X.length > 2) {
        const Xo = X.filter((_, j) => j !== i), Yo = Y.filter((_, j) => j !== i), mo = fitOne(m.hp, Xo, Yo, true);
        if (!mo.err) {
          const d = m.fitted[i] - mo.predict(X[i]);
          out.rows.push(['ŷ here with the point', F(m.fitted[i], 3)], ['ŷ here without it', F(mo.predict(X[i]), 3)], ['change in the fit (DFFIT)', F(d, 3)]);
          out.mini = (ctx, w, h) => {
            const v = PG.view(BOX, w, h, { pad: 6 });
            ctx.strokeStyle = C.line; ctx.beginPath(); ctx.moveTo(0, v.Y(0)); ctx.lineTo(w, v.Y(0)); ctx.stroke();
            X.forEach((x, j) => { ctx.beginPath(); ctx.arc(v.X(x), v.Y(Y[j]), j === i ? 4.5 : 2.2, 0, 7); ctx.fillStyle = j === i ? C.rose : PG.rgba(C.slate, 0.7); ctx.fill(); });
            curve(ctx, v, m.predict, slotCol(s, C), 2.2); curve(ctx, v, mo.predict, C.rose, 2, [5, 3]);
            PG.text(ctx, 'solid: fit with the point · dashed: without it', 8, 10, { C, size: 10, halo: true, color: C.ink2 });
          };
        }
      }
      return out;
    }
    function explainQuery(x, s, m, C) {
      const yhat = m.predict(x), head = `<p>${st.view === 'one' ? '' : dot(s, C, s + ' · ')}<b>${A.METHODS[m.method].name}</b> predicts ŷ(${F(x, 2)}) = <b>${F(yhat, 3)}</b>${hasTruth() ? ` (true f = ${F(A.trueF(truthPreset(), x), 3)})` : ''}.</p>`;
      if (m.kind === 'linear') {
        const terms = m.terms(x), big = terms.slice().sort((a, b) => Math.abs(b.term) - Math.abs(a.term));
        const sum = big.slice(0, 5).map(t => (t.term < 0 ? '' : '+') + T.n(t.term, 3)).join('') + (big.length > 5 ? `${big.slice(5).reduce((a, t) => a + t.term, 0) < 0 ? '' : '+'}${T.n(big.slice(5).reduce((a, t) => a + t.term, 0), 3)}` : '');
        return { body: head + `<p>The prediction is the intercept plus one term per feature: coefficient × standardized feature value. ${big.length > 5 ? 'The five largest terms are shown; the rest are added together.' : ''}${m.basis === 'poly' && m.p > 6 ? ' Large terms that cancel each other are the signature of an overfit polynomial.' : ''}</p>`,
          tex: [`\\hat y(x)=b+\\sum_j\\beta_j z_j(x)=${T.n(m.b0, 3)}${sum}=${T.n(yhat, 3)}`],
          rows: [['feature: φ(x) → z', 'β · z = term']].concat(big.slice(0, 8).map(t => [`\\(${t.tex}\\): ${F(t.phi, 3)} → ${F(t.z, 2)}`, `${F(t.beta, 3)} · ${F(t.z, 2)} = ${F(t.term, 3)}`])).concat(big.length > 8 ? [['…', `${big.length - 8} more`]] : []) };
      }
      if (m.kind === 'knn') {
        const e = m.explain(x), sw = e.neighbors.reduce((a, t) => a + t.w, 0);
        return { body: head + `<p>The ${m.k} nearest training points (purple, inside the shaded window) are averaged${m.weights === 'distance' ? ' with weights 1 / distance' : ''}.</p>`,
          tex: m.weights === 'distance' ? `\\hat y=\\frac{\\sum w_i y_i}{\\sum w_i}=\\frac{${T.n(e.neighbors.reduce((a, t) => a + t.w * t.y, 0), 3)}}{${T.n(sw, 3)}}=${T.n(yhat, 3)}` : `\\hat y=\\frac{1}{${m.k}}(${e.neighbors.slice(0, 6).map(t => T.n(t.y, 2)).join('+')}${m.k > 6 ? '+\\dots' : ''})=${T.n(yhat, 3)}`,
          rows: [['neighbor', 'distance · y' + (m.weights === 'distance' ? ' · weight' : '')]].concat(e.neighbors.slice(0, 10).map((t, r) => [`${r + 1}. #${t.i}`, `${F(t.d, 3)} · ${F(t.y, 3)}${m.weights === 'distance' ? ' · ' + F(t.w, 2) : ''}`])) };
      }
      const e = m.explain(x);
      return { body: head + '<p>Follow the cuts from the root; the leaf (shaded band) predicts the mean of its training points.</p>',
        steps: e.path.map(nd => nd.left ? `Is x ≤ ${F(nd.threshold, 3)}? <b>${x <= nd.threshold ? 'Yes' : 'No'}</b>. This node: ${nd.n} points, mean ${F(nd.value, 3)}, mean squared error ${F(nd.mse, 4)}; the cut lowers the sum of squared errors by ${F(nd.gain, 4)}.` : `<b>Leaf</b>: ${nd.n} points, mean ${F(nd.value, 3)}: ŷ = ${F(nd.value, 3)}.`),
        tex: '\\hat y(x)=\\bar y_{\\text{leaf}(x)}' };
    }
    function explainBV(x, C) {
      const out = { body: '', tex: [], rows: [] };
      for (const s of st.view === 'one' ? ['A'] : ['A', 'B']) {
        const b = cache.bv && (s === 'A' ? cache.bv.A : cache.bv.B); if (!b) continue;
        let j = 0; b.grid.forEach((g, t) => { if (Math.abs(g - x) < Math.abs(b.grid[j] - x)) j = t; });
        const g = b.grid[j], tot = b.bias2[j] + b.var[j] + b.noise[j], preds = b.preds.map(p => p[j]);
        out.body += `<p>${st.view === 'one' ? '' : dot(s, C, s + ' · ')}<b>${short(st.hp[s])}</b> at x = ${F(g, 2)}: across ${b.R} training sets the predictions average ${F(b.mean[j], 3)}; the true value is f = ${F(b.f[j], 3)}.</p>`;
        out.tex.push(`\\underbrace{${T.n(tot, 4)}}_{\\mathbb E(y-\\hat y)^2}=\\underbrace{${T.n(b.bias2[j], 4)}}_{\\text{bias}^2}+\\underbrace{${T.n(b.var[j], 4)}}_{\\text{variance}}+\\underbrace{${T.n(b.noise[j], 4)}}_{\\sigma^2}`);
        out.rows.push([`${s}: bias² = (${F(b.mean[j], 3)} − ${F(b.f[j], 3)})²`, F(b.bias2[j], 4)], [`${s}: variance of the ${b.R} predictions`, F(b.var[j], 4)]);
        if (s === 'A') out.mini = (ctx, w, h) => {
          const lo = Math.min(...preds, b.f[j]) - 0.1, hi = Math.max(...preds, b.f[j]) + 0.1, nb = 18, cnt = new Array(nb).fill(0);
          preds.forEach(p => cnt[Math.min(nb - 1, Math.floor((p - lo) / (hi - lo) * nb))]++);
          const mx = Math.max(...cnt), bw = (w - 20) / nb, X2 = t => 10 + (t - lo) / (hi - lo) * (w - 20);
          cnt.forEach((c, t) => { ctx.fillStyle = PG.rgba(C.blue, 0.7); ctx.fillRect(10 + t * bw, h - 14 - (h - 34) * c / mx, bw - 1, (h - 34) * c / mx); });
          ctx.strokeStyle = C.green; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(X2(b.f[j]), 18); ctx.lineTo(X2(b.f[j]), h - 14); ctx.stroke();
          ctx.strokeStyle = C.ink; ctx.setLineDash([4, 3]); ctx.beginPath(); ctx.moveTo(X2(b.mean[j]), 18); ctx.lineTo(X2(b.mean[j]), h - 14); ctx.stroke(); ctx.setLineDash([]);
          PG.text(ctx, 'ŷ(x) over the training sets · green: true f · dashed: mean', 8, 9, { C, size: 10, color: C.ink2 });
        };
      }
      out.body += '<p>Each training set has the same size and noise, drawn from the true curve with Gaussian noise (outliers and the extra leverage point are not resampled). Bias² is the squared gap between the average prediction and f; variance is how much the predictions spread.</p>';
      return out;
    }

    /* the Inspector card of a box (or bar) in the modes' panel: the numbers of the fitted model m at ◆ */
    function card(m, id, slot) {
      const C = PG.col(), q = st.q, h = st.hp[slot], pp = A.parts(m, q), all = A.parts(m, q, 1e9), name = A.METHODS[m.method].name, kick = `${name} at x = ${F(q, 2)}`;
      const sumTex = `\\hat y=${T.n(pp.base.v, 3)}${pp.items.map(t => (t.v < 0 ? '' : '+') + T.n(t.v, 3)).join('')}=${T.n(pp.total, 3)}`;
      if (id === 'out' || id === 'sum') {
        const intro = m.kind === 'linear' ? '<p>The prediction is the intercept plus one term per feature, β·z(x). The bars show the terms, largest first; teal pushes ŷ up, rose pushes it down.</p>'
          : m.kind === 'knn' ? `<p>Start from the mean of all ${m.n} targets, ȳ = ${F(m.ybar, 3)}. Each of the ${m.k} nearest points pulls toward its own y by its share of the weight: share × (yᵢ − ȳ). The pulls add up to ŷ − ȳ.</p>`
            : `<p>Start from the mean of all ${m.root.n} points (the root). Each answer on the path moves to the mean of a smaller group; the last group, the leaf, gives ŷ.</p>`;
        const truth = hasTruth() ? `<p>The true curve gives f(${F(q, 2)}) = ${F(A.trueF(truthPreset(), q), 3)}, so this fit is off by ŷ − f = ${F(pp.total - A.trueF(truthPreset(), q), 3)} here.</p>` : '';
        return { kicker: kick, title: `ŷ = ${F(pp.total, 3)}`, color: C.green, body: intro + truth + (EXT ? `<p>${tableNote(q, pp.total, null, 'predicted ' + esc(EXT.built.axes[1].name) + ' ≈')}</p>` : ''), tex: sumTex };
      }
      if (id === 'in') return { kicker: kick, title: `The input x = ${F(q, 2)}`, color: C.slate, body: `<p>The place ◆ where the method makes its prediction. Click or drag on the plot (or use the arrow keys on it) to move it.</p>${EXT ? `<p><b>In the table:</b> ${esc(EXT.built.axes[0].name)} = ${tick(EXT.built.axes[0], q)}.</p>` : ''}` };
      if (m.kind === 'linear') {
        const fm = m.fm, ft = m.feats(q);
        if (id === 'fit') return Object.assign({ kicker: 'How the weights were fitted', title: name, color: C.gold }, objective(h, m));
        if (id === 'b') return { kicker: kick, title: `Intercept b = ${F(m.b0, 3)}`, color: C.slate,
          body: m.method === 'huber' ? `<p>Huber fits the intercept together with the weights, with outliers down-weighted, so it is not the plain mean of y (ȳ = ${F(Y.reduce((a, v) => a + v, 0) / Y.length, 3)}).</p>` : `<p>Every standardized feature z has mean 0 over the training points, so the intercept is the mean of the training targets, and the penalty never touches it.</p>`,
          tex: m.method === 'huber' ? null : `b=\\bar y=\\frac1n\\sum_i y_i=${T.n(m.b0, 4)}` };
        const mt = id.match(/^([fw])(\d+)$/);
        if (mt) {
          const j = +mt[2]; if (j >= m.p) return null;
          const tj = `_{${j + 1}}`, phiTex = fm.basis === 'rbf' ? `\\phi${tj}(x)=e^{-(x-c${tj})^2/(2s^2)}=e^{-(${T.n(q, 3)}-${pn(fm.centers[j], 3)})^2/(2\\times${T.n(fm.width, 2)}^2)}=${T.n(ft.phi[j], 4)}` : `\\phi${tj}(x)=x^{${j + 1}}=${pn(q, 3)}^{${j + 1}}=${T.n(ft.phi[j], 4)}`;
          const zTex = `z${tj}=\\frac{\\phi${tj}-m${tj}}{s${tj}}=\\frac{${T.n(ft.phi[j], 4)}-${pn(m.mu[j], 4)}}{${T.n(m.sd[j], 4)}}=${T.n(ft.z[j], 3)}`;
          if (mt[1] === 'f') return { kicker: kick, title: `Feature ${sup(m.names[j])}`, color: C.blue,
            body: `<p>${fm.basis === 'rbf' ? `A bump centered at c = ${F(fm.centers[j], 3)} with width s = ${F(fm.width, 2)}: near 1 close to its center, near 0 far away.` : j ? `x raised to the power ${j + 1}.` : 'x itself.'} It is then standardized with the mean m and standard deviation s of this feature over the training points, so every feature has the same scale.</p>`,
            tex: [phiTex, zTex], rows: [['mean m over the training points', F(m.mu[j], 4)], ['standard deviation s', F(m.sd[j], 4)]] };
          const t = all.items.find(u => u.j === j);
          return { kicker: kick, title: `Term of ${sup(m.names[j])}: ${F(t.v, 3)}`, color: C.purple,
            body: `<p>The weight β was set when the model was fitted (the box "fitted by"); here it multiplies the standardized feature. ${m.beta[j] === 0 ? 'The penalty set this weight to exactly 0: the feature is switched off.' : `On the original scale of the feature it is β / s = ${F(m.beta[j] / m.sd[j], 4)}.`} This term ranks ${all.items.indexOf(t) + 1} of ${m.p} by size at ◆.</p>`,
            tex: `\\beta${tj}z${tj}=${pn(m.beta[j], 4)}\\times${pn(ft.z[j], 3)}=${T.n(t.v, 4)}` };
        }
        if (id === 'fo' || id === 'wo') {
          const lp = pp.items.find(t => t.id === 'wo'); if (!lp) return null;
          return { kicker: kick, title: `${lp.n} smaller terms: ${F(lp.v, 3)} together`, color: C.purple, body: '<p>The terms not drawn as their own box, added together. Each is β·z for one feature.</p>',
            rows: [['feature', 'β · z = term']].concat(lp.rest.slice(0, 10).map(t => [sup(m.names[t.j]), `${F(t.beta, 3)} · ${F(t.z, 2)} = ${F(t.v, 3)}`])).concat(lp.rest.length > 10 ? [['…', `${lp.rest.length - 10} more`]] : []) };
        }
        return null;
      }
      if (m.kind === 'knn') {
        const its = all.items;
        if (id === 'mean') return { kicker: kick, title: `ȳ = ${F(m.ybar, 3)}`, color: C.slate, body: `<p>The mean of all ${m.n} training targets: the prediction you would make knowing nothing about x. The neighbors pull ŷ away from it.</p>`, tex: `\\bar y=\\frac1n\\sum_i y_i=${T.n(m.ybar, 4)}` };
        if (id === 'dist') return { kicker: kick, title: `Distances to all ${m.n} points`, color: C.blue,
          body: `<p>Measure |x − xᵢ| to every training point and keep the k = ${m.k} smallest. The ${m.k}th distance is ${F(its[its.length - 1].d, 3)}: the shaded window on the plot.</p>`, tex: 'd_i=|x-x_i|',
          rows: [['nearest', 'distance']].concat(its.slice(0, 5).map((t, r) => [`${r + 1}. #${t.i} (x = ${F(X[t.i], 3)})`, F(t.d, 3)])) };
        if (id === 'avg') return { kicker: kick, title: `${m.weights === 'distance' ? 'Weighted average' : 'Average'} = ${F(pp.total, 3)}`, color: C.gold,
          body: `<p>${m.weights === 'distance' ? 'Each neighbor counts with weight 1 / distance, so the closest ones count most.' : 'Each of the k neighbors counts the same.'} Written as pulls away from the mean ȳ, the same average reads ŷ = ȳ + Σ share × (yᵢ − ȳ).</p>`,
          tex: [m.weights === 'distance' ? `\\hat y=\\frac{\\sum w_i y_i}{\\sum w_i},\\ w_i=1/d_i` : `\\hat y=\\frac1{${m.k}}\\sum_{i\\in N_k}y_i`, sumTex] };
        const mt = id.match(/^nb(\d+)$/);
        if (mt) {
          const t = its[+mt[1]]; if (!t) return null;
          return { kicker: kick, title: `Neighbor ${+mt[1] + 1}: point #${t.i}`, color: C.purple,
            body: `<p>Training point #${t.i} at x = ${F(X[t.i], 3)} with y = ${F(t.y, 3)}, at distance ${F(t.d, 3)} from ◆. Its share of the average is ${F(t.share, 3)}, so it pulls ŷ ${t.v >= 0 ? 'up' : 'down'} by ${F(Math.abs(t.v), 3)}.</p>`,
            tex: `\\text{pull}=\\text{share}\\times(y_i-\\bar y)=${T.n(t.share, 3)}\\times(${T.n(t.y, 3)}-${pn(m.ybar, 3)})=${T.n(t.v, 4)}` };
        }
        if (id === 'nbo') {
          const lp = pp.items.find(t => t.id === 'nbo'); if (!lp) return null;
          return { kicker: kick, title: `${lp.n} farther neighbors pull ${F(lp.v, 3)}`, color: C.purple, body: '<p>The neighbors not drawn as their own box, added together.</p>',
            rows: [['neighbor', 'share · y → pull']].concat(lp.rest.slice(0, 10).map(t => [`#${t.i} (d = ${F(t.d, 3)})`, `${F(t.share, 3)} · ${F(t.y, 2)} → ${F(t.v, 3)}`])).concat(lp.rest.length > 10 ? [['…', `${lp.rest.length - 10} more`]] : []) };
        }
        return null;
      }
      const mt = id.match(/^([no])(\d+)$/); if (!mt) return null;
      const nd = findNode(m.root, +mt[2]); if (!nd) return null;
      const onPath = pp.path.includes(nd), it = pp.items.find(t => t.node === nd);
      const rows = [['points', String(nd.n)], ['mean of their y', F(nd.value, 4)], ['mean squared error', F(nd.mse, 4)]];
      if (nd.left) rows.push(['the cut lowers the SSE by', F(nd.gain, 4)], ['left (x ≤ t) · right', `${nd.left.n} pts, mean ${F(nd.left.value, 3)} · ${nd.right.n} pts, mean ${F(nd.right.value, 3)}`]);
      return { kicker: kick, title: nd.left ? `Is x ≤ ${F(nd.threshold, 3)}?` : `Leaf with ${nd.n} points`, color: nd.left ? C.blue : C.green,
        body: `<p>${nd.id === m.root.id ? 'The root holds every training point.' : `This group holds the training points with ${F(Math.max(-1, nd.lo), 3)} < x ≤ ${F(Math.min(1, nd.hi), 3)}.`} ${nd.left ? `Its cut at t = ${F(nd.threshold, 3)} is the threshold that lowers the sum of squared errors the most.` : 'It is not cut further, so it predicts the mean of its points.'} ${onPath ? (nd.left ? `◆ answers ${q <= nd.threshold ? 'yes' : 'no'}.` : 'ŷ at ◆ is this mean.') : '◆ does not go this way.'}</p>${it ? `<p>Moving here from its parent changes the running prediction by ${F(it.v, 3)}.</p>` : ''}`,
        tex: it ? `\\bar y_{\\text{here}}-\\bar y_{\\text{parent}}=${T.n(nd.value, 3)}-${pn(it.parent.value, 3)}=${T.n(it.v, 4)}` : nd.left ? '\\mathrm{SSE}=\\sum_i (y_i-\\bar y)^2' : null, rows };
    }
    function errCard(k) {
      const C = PG.col(), nm = { train: 'Training error', cv: 'Five-fold cross-validation error', test: 'Error on fresh test points' }[k];
      const body = { train: '<p>The mean squared error (MSE) on the points each model was fitted to. It always falls as a model gets more flexible, so it flatters the flexible one.</p>',
        cv: '<p>Five-fold cross-validation (CV): split the points into five parts, predict each part with a model fitted to the other four, and average the squared errors. It estimates the error on new points from the data you have.</p>',
        test: hasTruth() ? '<p>The MSE on 300 fresh points drawn from the true curve with the same noise. The noise variance is the floor no model can beat.</p>' : '<p>Real or drawn data has no true curve, so there are no fresh test points here: read the CV error instead.</p>' }[k];
      const v = s => (errs && errs[s] && isFinite(errs[s][k]) ? F(errs[s][k], 4) : '–');
      return { kicker: 'Showdown · errors', title: nm, color: C.purple, body, tex: '\\mathrm{MSE}=\\frac1n\\sum_i\\big(y_i-\\hat y(x_i)\\big)^2',
        rows: [[`A · ${esc(short(st.hp.A))}`, v('A')], [`B · ${esc(short(st.hp.B))}`, v('B')]].concat(k === 'test' && hasTruth() && st.preset !== 'hetero' ? [['noise variance σ² (the floor)', F(st.noise ** 2, 4)]] : []) };
    }
    function inflCard(i) {
      const C = PG.col(), inf = cache.infl, m = fit.A; if (!inf || X[i] == null || !m || m.err) return null;
      const rows = [['influence I', F(inf.v[i], 5)], ['rank', `${inf.order.indexOf(i) + 1} of ${inf.order.length}`], ['residual y − ŷ', F(Y[i] - m.fitted[i], 3)]];
      if (m.lev && (m.method === 'ols' || m.method === 'ridge')) rows.push(['leverage h', F(m.lev[i], 3)]);
      if (m.cook) rows.push(["Cook's distance D", F(m.cook[i], 3)]);
      return { kicker: `${A.METHODS[m.method].name} · influence`, title: `Point #${i}: x = ${F(X[i], 3)}, y = ${F(Y[i], 3)}`, color: i === inf.top ? C.gold : C.slate,
        body: `<p>Refit without this point and compare the fitted values at all ${X.length} training points. The mean of the squared changes is its influence. ${m.cook ? 'For least squares it equals Cook\'s distance × p s² / n, so the two rank the points the same way.' : ''}</p>`,
        tex: `I_i=\\frac1n\\sum_j\\big(\\hat y(x_j)-\\hat y_{(-i)}(x_j)\\big)^2=${T.n(inf.v[i], 5)}`, rows, foot: tableNote(X[i], Y[i], i) };
    }
    // a mode with no box chosen: the prediction at ◆ (or the guess card)
    function mixIdle() {
      const m = fit.A;
      if (!m || m.err) return { kicker: A.METHODS[st.hp.A.method].name, title: 'No model yet', body: `<p>${esc((m && m.err) || 'Add points.')}</p>` };
      if (st.mx === 'guess' && !st.locked) return { kicker: 'Guess first', title: st.gk === 'y' ? 'Make your guess' : 'Pick a point', body: st.gk === 'y' ? '<p>The Inspector opens after you lock in your guess. Click the plot where you think the curve passes, then press Lock in.</p>' : '<p>The Inspector opens after you pick. Click the point you think matters most.</p>' };
      if (st.mx === 'guess' && st.gk === 'pt') { const c = inflCard(cache.infl ? cache.infl.top : -1); if (c) { c.foot = 'Click any bar to read another point.'; return c; } }
      const c = card(m, 'out', 'A');
      c.foot = 'Click any box in the diagram (or any bar) to see its math.' + (st.mx === 'showdown' ? ' This card shows model A; click a bar of B for its parts.' : '') + extAbout();
      return c;
    }
    const insp = PG.inspector(L.insp, {
      same: (a, b) => a && b && a.kind === b.kind && a.id === b.id && (a.slot || 'A') === (b.slot || 'A'),
      idle: () => {
        if (mixOn()) return mixIdle();
        const h = st.hp.A, m = fit.A, c = objective(h, m && !m.err ? m : null);
        const panelNote = { resid: 'The lower panel shows each residual as a stem; click one to inspect that point.', coef: PEN[h.method] ? 'The lower panel traces every coefficient as λ changes; drag the black marker to set λ, click a line to inspect a coefficient.' : 'The lower panel shows the coefficients; choose ridge, lasso or elastic net to see how they change with λ.', bv: 'The lower panel splits the expected test error into noise, bias² and variance at every x; click it to read the numbers.', cx: 'The lower panel shows training, cross-validation and test error as the model grows more flexible; click a setting to use it.' }[st.panel];
        return Object.assign({ kicker: A.METHODS[h.method].name + (st.view === 'one' ? '' : ' (model A)'), title: 'What it minimizes', color: C0().blue, foot: 'Click a point or any place on the plot to see the numbers behind it; drag points to move them. ' + panelNote + (m && m.err ? ' ' + m.err : '') + extAbout() }, c);
      },
      explain: sel => {
        if (mixOn()) {
          if (sel.kind !== 'box' || (st.mx === 'guess' && !st.locked)) return mixIdle();
          if (sel.id.startsWith('e-')) return errCard(sel.id.slice(2));
          if (/^i\d+$/.test(sel.id)) return inflCard(+sel.id.slice(1)) || mixIdle();
          const m = fit[sel.slot]; if (!m || m.err) return mixIdle();
          const c = card(m, sel.id, sel.slot); if (!c) return mixIdle();
          if (st.mx === 'showdown') c.kicker = sel.slot + ' · ' + c.kicker;
          if (st.mx === 'steps') { const s = seq(m, st.q), i = s.indexOf(sel.id); if (i >= 0) c.kicker = `Step ${i + 1} of ${s.length} · ` + c.kicker; }
          return c;
        }
        const C = PG.col(), models = (st.view === 'one' ? ['A'] : ['A', 'B']).map(s => [s, fit[s]]).filter(([, m]) => m && !m.err);
        if (sel.kind === 'coef') {
          const m = fit.A; if (!m || m.err || m.kind !== 'linear' || !m.names[sel.id]) return { title: 'No coefficient', body: '<p>Pick a linear model.</p>' };
          const j = sel.id, pth = PEN[m.method] && cache.path && cache.path.B[0] && cache.path.B[0].length === m.p ? cache.path : null;
          let enter = null; if (pth) for (let t = 0; t < pth.lams.length; t++) if (Math.abs(pth.B[t][j]) > 1e-10) { enter = pth.lams[t]; break; }
          return { kicker: `Coefficient β${j + 1} · feature ${m.names[j]}`, title: `β = ${F(m.beta[j], 4)}`, color: C.P[(j + 2) % 8],
            body: `<p>The standardized coefficient multiplies \\(z_{${j + 1}}=(${m.tex[j]}-m_{${j + 1}})/s_{${j + 1}}\\) with m = ${F(m.mu[j], 3)} and s = ${F(m.sd[j], 3)}. On the original scale of the feature it is β / s = ${F(m.beta[j] / m.sd[j], 4)}.</p>` + (pth ? `<p>${m.method === 'ridge' ? 'Ridge shrinks it smoothly toward 0 as λ grows; it never reaches exactly 0.' : enter == null ? 'It stays at 0 over the whole λ range shown.' : `It becomes nonzero once λ drops below about ${enter.toPrecision(2)}: the lasso penalty switches features on one at a time.`}</p>` : ''),
            rows: [['value now (λ = ' + (PEN[m.method] ? m.lambda.toPrecision(2) : '–') + ')', F(m.beta[j], 4)], ['on the original scale', F(m.beta[j] / m.sd[j], 4)], ['feature mean · sd', `${F(m.mu[j], 3)} · ${F(m.sd[j], 3)}`]],
            mini: pth ? (ctx, w, h) => { const vals = pth.B.map(b => b[j]), lo = Math.min(0, ...vals), hi = Math.max(0, ...vals), pad = 0.1 * (hi - lo || 1), l0 = Math.log10(A.LAM_RANGE[0]), l1 = Math.log10(A.LAM_RANGE[1]), v = PG.view({ x0: l0, x1: l1, y0: lo - pad, y1: hi + pad }, w, h, { pad: 8 }); ctx.strokeStyle = C.line; ctx.beginPath(); ctx.moveTo(0, v.Y(0)); ctx.lineTo(w, v.Y(0)); ctx.stroke(); ctx.beginPath(); pth.lams.forEach((lm, t) => (t ? ctx.lineTo(v.X(Math.log10(lm)), v.Y(vals[t])) : ctx.moveTo(v.X(Math.log10(lm)), v.Y(vals[t])))); ctx.strokeStyle = C.P[(j + 2) % 8]; ctx.lineWidth = 2.4; ctx.stroke(); const lx = v.X(Math.log10(m.lambda)); ctx.strokeStyle = C.ink; ctx.beginPath(); ctx.moveTo(lx, 0); ctx.lineTo(lx, h); ctx.stroke(); PG.text(ctx, `β${j + 1} against log₁₀ λ`, 8, 10, { C, size: 10, color: C.ink2 }); } : null };
        }
        if (sel.kind === 'cx') {
          const cx = cache.cx, r = cx && cx.rows.find(t => t.v === sel.id); if (!r) return null;
          const best = cx.rows.reduce((a, t) => (t.cv < a.cv ? t : a), cx.rows[0]);
          return { kicker: `${short(st.hp.A)} · ${cx.spec.label} = ${r.v}`, title: !hasTruth() ? `CV MSE ${F(r.cv, 4)}` : `Test MSE ${F(r.test, 4)}`, color: C.purple,
            body: `<p>Errors are mean squared errors (MSE). Training error always falls as the model gets more flexible; the error on new points falls, then rises once the model starts fitting the noise. Five-fold cross-validation (CV) estimates that test error from the data you have: each fifth is predicted by a model fitted to the other four.</p><p>The lowest CV error is at ${cx.spec.label} = ${best.v} (CV MSE ${F(best.cv, 4)}).</p>`,
            tex: `\\mathrm{CV}_5=\\frac1n\\sum_{k=1}^{5}\\sum_{i\\in\\text{fold }k}\\big(y_i-\\hat y^{(-k)}(x_i)\\big)^2=${T.n(r.cv, 4)}`,
            rows: [['training MSE', F(r.train, 4)], ['5-fold CV MSE', F(r.cv, 4)], ['fresh test MSE (300 points)', !hasTruth() ? 'no true curve' : F(r.test, 4)], ['effective degrees of freedom', F(r.df, 1)], ['noise variance σ² (best possible)', !hasTruth() ? 'unknown' : st.preset === 'hetero' ? 'varies with x' : F(st.noise ** 2, 4)]] };
        }
        if (!models.length) return { title: 'No model yet', body: `<p>${(fit.A && fit.A.err) || 'Add points.'}</p>` };
        if (sel.kind === 'pt') {
          if (X[sel.id] == null) return null;
          const parts = models.map(([s, m]) => explainPoint(sel.id, s, m, C));
          const top = parts[0];
          return { kicker: `Training point #${sel.id}`, title: `x = ${F(X[sel.id], 3)}, y = ${F(Y[sel.id], 3)}`, color: C.slate,
            body: parts.map((p, i) => `<div class="${i ? 'rg-two' : ''}">${p.body}${p.tex.map(t => `<div class="pg-ieq">$$${t}$$</div>`).join('')}</div>`).join(''), rows: top.rows, mini: top.mini, foot: tableNote(X[sel.id], Y[sel.id], sel.id) };
        }
        if (sel.kind === 'q') {
          const x = sel.x;
          if (st.panel === 'bv' && cache.bv) { const b = explainBV(x, C); return { kicker: `Bias and variance at x = ${F(x, 2)}`, title: 'Where the expected error comes from', color: C.purple, body: b.body, tex: b.tex, rows: b.rows, mini: b.mini }; }
          const parts = models.map(([s, m]) => explainQuery(x, s, m, C));
          const foot = EXT ? tableNote(x, models[0][1].predict(x), null, 'predicted ' + esc(EXT.built.axes[1].name) + ' ≈') : '';
          if (parts.length === 1) return Object.assign({ kicker: `The place x = ${F(x, 2)}`, title: 'How the prediction is built', color: C.blue, foot }, parts[0]);
          const html = parts.map((p, i) => `<div class="${i ? 'rg-two' : ''}">${p.body}${(Array.isArray(p.tex) ? p.tex : p.tex ? [p.tex] : []).map(t => `<div class="pg-ieq">$$${t}$$</div>`).join('')}${p.steps ? `<ol class="pg-isteps">${p.steps.map(t => `<li>${t}</li>`).join('')}</ol>` : ''}${p.rows ? `<table class="pg-irows">${p.rows.map(r => `<tr><th>${r[0]}</th><td>${r[1]}</td></tr>`).join('')}</table>` : ''}</div>`).join('');
          return { kicker: `The place x = ${F(x, 2)}`, title: `A: ${F(models[0][1].predict(x), 3)} · B: ${F(models[1][1].predict(x), 3)}`, color: C.purple, body: html, foot };
        }
        return null;
      },
      onPin: () => draw()
    });
    function C0() { return PG.col(); }

    /* ---------- start ---------- */
    buildStage(); syncRail(); newData();
    const offDrop = HAS_DATA ? PG.data.dropTarget(L.stage, f => openData(f)) : () => {};
    const offR = PG.onResize(L.stage, () => { sideBySide(); draw(); }), offT = PG.onTheme(() => { draw(); renderMix(); });
    api.about(`<h2>How to use this lab</h2>
<ul><li><b>Read the numbers.</b> The three tiles give the mean squared error (MSE) on the training points, its five-fold cross-validation (CV) estimate, and the MSE on fresh points from the true curve.</li>
<li><b>Inspect.</b> Hover a point or any place on the plot; click to pin it (Esc clears). For a point you get its residual, its leverage and Cook's distance (least squares), its Huber weight, and a picture of the fit with and without it. For a place you get the prediction written out as intercept plus one term per feature.</li>
<li><b>Edit the data.</b> Drag points (watch the line swing when you drag a point at the edge), or switch to "+ Add" and "Erase". "Draw your own" starts empty.</li>
<li><b>Compare.</b> "Two, overlaid" draws model A in blue and B in orange on the same points; "Side by side" gives each its own plot.</li>
<li><b>Lower panel.</b> Residuals; coefficients (with ridge, lasso or elastic net: every coefficient against λ, and you can drag λ); bias–variance (fits on many fresh training sets, the fan, and the error split into bias², variance and noise at each x); error against complexity (training, five-fold cross-validation and fresh test error).</li>
<li><b>Modes.</b> The tabs above the lab pick a mode; "Classic" is the lab described above. The other modes reason about one place ◆ on the x axis (click or drag on the plot to move it). <i>Detective</i> draws the method as a block diagram (features and weights, the nearest neighbors, or the questions of the tree) and shows the prediction adding up from its parts. <i>Step by step</i> replays the diagram one box at a time while the plot builds the prediction. <i>Showdown</i> puts a rival (Model B) on the same points, shades the gap between the two curves and compares their errors. <i>Guess first</i> hides the answer until you guess ŷ at ◆, or the point whose removal moves the fit the most. Click any box or bar for its math in the Inspector.</li>
${HAS_DATA ? '<li><b>Your data.</b> “Your data…” opens a table: choose a comma-separated values (CSV) file, drop it on the plot, paste it, or start from a real dataset (iris petals, wine chemistry, breast cancer cells). Pick the number to predict and the column for the horizontal axis (or the first principal component of the other columns). The table is read in your browser and never uploaded; “Download CSV” saves the points as they are now.</li>' : ''}</ul>
<h2>Things to try</h2>
<ul><li>"A high-leverage point" with least squares, degree 1: drag the lonely point at the right up and down. Why does it move the line so much more than a point in the middle? Read \\(h_{ii}\\) and Cook's distance.</li>
<li>"Line with outliers", least squares against Huber, both degree 1 (the default). Which points does Huber fade out, and what is its fitted σ? Raise ε to 3: what happens?</li>
<li>"Sine wave", 15 points, least squares, degree 12, with "Each term β·z(x)" on. Then switch to ridge with λ = 0.01. What happened to the huge terms that cancel?</li>
<li>Lasso, degree 10, lower panel "Coefficients": drag λ from 3 down to 10⁻⁵. In what order do the powers of x enter, and how many are nonzero at the λ with the best CV error?</li>
<li>Bias–variance panel on "Sine wave": compare k-nearest neighbors (k-NN) with k = 1 and k = 15 (two models, overlaid). Where along x is bias the problem, and where is variance?</li>
<li>Error vs complexity with least squares on "Sine wave", 20 points, noise 0.3: at which degree does the test error start to rise? Does five-fold CV find it?</li>
<li>"Growing noise": why does a single model's residual plot fan out to the right, and why does the bias–variance panel's gray noise band grow?</li>
<li>Detective with a regression tree on "Step": move ◆ across the jump. How many questions does the path ask, and which answer moves ŷ the most?</li>
<li>Guess first, "The most influential point", on "A high-leverage point": then switch the method to Huber and guess again.</li></ul>
<p>All seven methods are written from scratch for this page and checked against scikit-learn (LinearRegression, Ridge, Lasso, ElasticNet, HuberRegressor, KNeighborsRegressor, DecisionTreeRegressor) and NumPy (leverage, Cook's distance, the bias–variance split, the parts of each prediction and the influence of each point).</p>`);
    return { destroy() { dead = true; offR(); offT(); offDrop(); insp.destroy(); stopStory(); modeBar.destroy(); cancelAnimationFrame(soon); cancelAnimationFrame(dsoon); cancelAnimationFrame(msoon); clearTimeout(pTimer); clearTimeout(saveT); clearTimeout(errT); mains.forEach(o => o.off && o.off()); if (panel && panel.off) panel.off(); } };
  });
})();
