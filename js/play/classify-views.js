/* Classifier studio, the explain modes: block diagrams of all ten methods (each in its own shape), the evidence
   waterfall, the method map, and an Inspector card for every box. Two or three classes. Used by classify.js;
   the numbers come from the fitted models (classify-algo.js) and classify-views-algo.js.

     PG.clviews.diagram(m, q, ctx)   → SVG of the method at the place q, boxes carry data-id
     PG.clviews.waterfall(m, q, ctx) → SVG of the evidence for one class against another
     PG.clviews.map(ctx)             → SVG of the ten methods, grouped, with how they are related
     PG.clviews.card(m, q, id, ctx)  → an Inspector card for box id (null: the decision)
     PG.clviews.seq(m, q)            → the order of the boxes for the step-by-step replay
   ctx: { X, Y (all points), name(c) (class name, HTML-safe), C (PG.col()), sel, dim (Set), prefix (put before every
          box id, e.g. 'B|' for the second model of a showdown), unit(f, v) (the value in the table's own units, or ''), acc(k), fitOf(k), cur } */
(function () {
  'use strict';
  const V = () => window.PGA.classifyViews, CA = () => window.PGA.classify, M = window.PGM;
  const CLS = ['A', 'B', 'C'], MK = ['●', '■', '▲'];
  const f = (x, n = 2) => (x === Infinity ? '∞' : x === -Infinity ? '−∞' : (Math.abs(x) < 0.5 * Math.pow(10, -n) ? 0 : x).toFixed(n));
  const sum = a => a.reduce((s, v) => s + v, 0);
  const NAMES = () => Object.fromEntries(Object.entries(CA().MODELS).map(([k, v]) => [k, v.name]));
  const xs = j => (j ? 'x₂' : 'x₁');
  const tx = s => s.replace(/x_1/g, 'x₁').replace(/x_2/g, 'x₂').replace(/\^2/g, '²').replace(/\^3/g, '³').replace(/\^4/g, '⁴').replace(/\^5/g, '⁵').replace(/\^6/g, '⁶').replace(/\^\{?(\d)\}?/g, '^$1');
  const kc = c => 'cl-k' + c;
  const cn = (ctx, c) => `${MK[c]} ${ctx.name(c)}`;
  const ids = (m, i) => (m.ids ? m.ids[i] : i);

  /* ---------- svg helpers ---------- */
  function kit(ctx) {
    const P = ctx.prefix || '';
    const node = (id, x, y, w, h, c, t1, t2, extra = '') => `<g class="cl-n ${c} ${ctx.sel === P + id ? 'on' : ''} ${ctx.dim && ctx.dim.has(id) ? 'dim' : ''} ${extra}" data-id="${P}${id}"><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6"/>${t2 != null ? `<text x="${x + w / 2}" y="${y + h / 2 - 4}" text-anchor="middle">${t1}</text><text class="s" x="${x + w / 2}" y="${y + h / 2 + 10}" text-anchor="middle">${t2}</text>` : `<text x="${x + w / 2}" y="${y + h / 2 + 4}" text-anchor="middle">${t1}</text>`}</g>`;
    const edge = (x1, y1, x2, y2, lit, sw, c) => `<path class="cl-e ${lit ? 'lit' : ''}" d="M${x1} ${y1} C${(x1 + x2) / 2} ${y1} ${(x1 + x2) / 2} ${y2} ${x2} ${y2}"${sw ? ` style="stroke-width:${sw.toFixed(2)}${c != null ? `;stroke:var(--p-${['blue', 'orange', 'teal'][c]});opacity:.8` : ''}"` : ''}/>`;
    const lab = (x, y, t, cls = '', anchor = 'middle', c) => `<text class="cl-lb ${cls}" x="${x}" y="${y}" text-anchor="${anchor}"${c != null ? ` style="fill:var(--p-${['blue', 'orange', 'teal'][c]})"` : ''}>${t}</text>`;
    return { node, edge, lab };
  }
  const svg = (H, body) => `<svg class="cl-svg" viewBox="0 0 640 ${Math.ceil(H)}" role="img">${body}</svg>`;

  /* ---------- the block diagram of each method ---------- */
  function diagram(m, q, ctx) {
    const { node, edge, lab } = kit(ctx), K = m.Kt, ex = m.explain(q), pred = CA().predict(m, q);
    const out = (x, y, w = 88, h = 40) => node('out', x, y, w, h, kc(pred), cn(ctx, pred), 'prediction');
    let h = '', H = 200;
    if (m.kind === 'logreg') {
      const J = m.names.length, score = j => (K === 2 ? Math.abs(ex.terms[0][j]) : Math.max(...ex.terms.map(t => Math.abs(t[j]))));
      const top = [...Array(J).keys()].sort((a, b) => score(b) - score(a)).slice(0, 8).sort((a, b) => a - b), more = J - top.length;
      const rows = top.length + (more ? 1 : 0), rowH = 25, mid = 30 + rows * rowH / 2, mx = Math.max(1e-9, ...top.map(score));
      h += lab(76, 18, `features φ(x)${more ? ` · top ${top.length} of ${J}` : ''}`, 'h') + lab(340, 18, K === 2 ? 'weighted sum' : 'one sum per class', 'h') + lab(470, 18, K === 2 ? 'sigmoid' : 'softmax', 'h');
      if (K === 2) {
        top.forEach((j, r) => { const y = 30 + r * rowH, t = ex.terms[0][j]; h += edge(150, y + 10, 300, mid, false, 0.8 + 5 * Math.abs(t) / mx, t >= 0 ? 1 : 0) + node(`f${j}`, 12, y, 138, 21, 'cl-sl', `${tx(m.names[j])} = ${f(ex.features[j])}`); });
        if (more) h += node('fm', 12, 30 + top.length * rowH, 138, 21, 'cl-sl', `+ ${more} smaller terms`);
        h += node('sum', 300, mid - 26, 90, 52, 'cl-pu', 'Σ + b', `z = ${f(ex.z[0])}`) + edge(390, mid, 430, mid) + node('sig', 430, mid - 26, 90, 52, 'cl-pu', 'σ(z)', `P(B) = ${f(ex.proba[1], 3)}`) + edge(520, mid, 548, mid) + out(548, mid - 20, 84);
        H = Math.max(30 + rows * rowH, mid + 70) + 34;
        h += lab(470, H - 22, 'edge width = |weight × feature|; its color is', 's') + lab(470, H - 8, 'the class it pushes toward', 's');
      } else {
        const sy = c => mid - 78 + c * 56;
        top.forEach((j, r) => { const y = 30 + r * rowH; for (let c = 0; c < K; c++) h += edge(150, y + 10, 300, sy(c) + 22, false, 0.5 + 3.5 * Math.abs(ex.terms[c][j]) / mx, c); h += node(`f${j}`, 12, y, 138, 21, 'cl-sl', `${tx(m.names[j])} = ${f(ex.features[j])}`); });
        if (more) h += node('fm', 12, 30 + top.length * rowH, 138, 21, 'cl-sl', `+ ${more} smaller terms`);
        for (let c = 0; c < K; c++) h += node(`s${c}`, 300, sy(c), 100, 44, kc(c), `z for ${CLS[c]}`, f(ex.z[c])) + edge(400, sy(c) + 22, 440, mid);
        h += node('sig', 440, mid - 26, 92, 52, 'cl-pu', 'softmax', `P = ${f(ex.proba[pred], 3)}`) + edge(532, mid, 548, mid) + out(548, mid - 20, 84);
        H = Math.max(30 + rows * rowH, sy(K - 1) + 50) + 26;
        h += lab(470, H - 8, 'edge width = |weight × feature|, one color per class', 's');
      }
    } else if (m.kind === 'knn') {
      const nb = ex.neighbors, show = nb.slice(0, 12), rowH = 26, rows = show.length + (nb.length > 12 ? 1 : 0), mid = 30 + rows * rowH / 2;
      const inf = nb.some(t => !isFinite(t.w)), v = M.zeros(K); nb.forEach(t => (v[t.c] += inf ? (isFinite(t.w) ? 0 : 1) : t.w));
      h += lab(60, 18, 'the place', 'h') + lab(245, 18, `k = ${nb.length} nearest of ${m.ids ? m.ids.length : ctx.X.length}`, 'h') + lab(450, 18, m.weights === 'distance' ? 'vote (1 / distance)' : 'vote', 'h');
      h += node('q', 14, mid - 20, 92, 40, 'cl-sl', 'x = ◆', `(${f(q[0])}, ${f(q[1])})`);
      const vy = c => mid - K * 23 + c * 46;
      show.forEach((t, j) => { const y = 30 + j * rowH; h += edge(106, mid, 180, y + 11) + node(`nb${j}`, 180, y, 140, 22, kc(t.c), `#${ids(m, t.i)}  d = ${f(t.d, 3)}`) + edge(320, y + 11, 400, vy(t.c) + 20); });
      if (nb.length > 12) h += node('nbm', 180, 30 + 12 * rowH, 140, 22, 'cl-sl', `+ ${nb.length - 12} more`);
      for (let c = 0; c < K; c++) h += node(`v${c}`, 400, vy(c), 110, 40, kc(c), cn(ctx, c), m.weights === 'distance' ? `weight ${f(v[c], 2)}` : `${v[c]} vote${v[c] === 1 ? '' : 's'}`);
      h += edge(510, mid, 540, mid) + out(540, mid - 20);
      H = Math.max(30 + rows * rowH, vy(K - 1) + 46) + 12;
    } else if (m.kind === 'gnb' || m.kind === 'qda') {
      const g = m.kind === 'gnb', rh = K === 2 ? 84 : 70;
      const heads = g ? ['log prior', 'log p(x₁ | c)', 'log p(x₂ | c)', 'sum', 'P(c | x)'] : ['−½ log|Σ| (size)', '−½ d² (distance)', 'log π (prior)', 'score δ', 'P(c | x)'];
      h += heads.map((t, i) => lab(72 + i * 118, 20, t, 'h')).join('');
      for (let c = 0; c < K; c++) {
        const y = 42 + c * rh, pr = g ? null : ex.parts[c];
        h += lab(30, y - 6, cn(ctx, c), '', 'start', c);
        const vals = g ? [ex.logPrior[c], ex.ll[c][0], ex.ll[c][1], ex.joint[c]] : [-0.5 * pr.logdet, -0.5 * pr.maha, pr.logPrior, ex.delta[c]];
        const subs = g ? ['prior', 'feature 1', 'feature 2', 'Σ'] : ['ellipse size', `d² = ${f(pr.maha, 2)}`, 'class share', 'sum'];
        vals.forEach((val, i) => { h += node(`${g ? 'g' : 'qd'}${c}_${i}`, 30 + i * 118, y, 84, 44, i === 3 ? 'cl-pu' : kc(c), f(val, 3), subs[i]); if (i < 3) h += lab(30 + i * 118 + 101, y + 27, i < 2 ? '+' : '='); });
        h += node(`p${c}`, 502, y, 104, 44, kc(c), `${(100 * ex.proba[c]).toFixed(1)}%`, 'softmax');
      }
      H = 42 + K * rh + 14;
      h += g ? lab(320, H - 6, 'Naive: given the class, the two features are independent, so their log likelihoods simply add.', 's')
        : lab(320, H - 18, 'd² is the distance to the class mean along that class\'s own ellipse (Mahalanobis).', 's') + lab(320, H - 4, 'Each class has its own covariance Σ, so the boundary curves (a conic).', 's');
      H += g ? 0 : 6;
    } else if (m.kind === 'lda') {
      const rh = K === 2 ? 100 : 72, mid = 40 + (K - 1) * rh / 2 + 22;
      h += lab(56, 18, 'the place', 'h') + lab(210, 18, 'weights · x', 'h') + lab(360, 18, 'offset (mean, prior)', 'h') + lab(492, 18, 'score δ', 'h');
      h += node('q', 12, mid - 20, 92, 40, 'cl-sl', 'x = ◆', `(${f(q[0])}, ${f(q[1])})`);
      for (let c = 0; c < K; c++) {
        const y = 40 + c * rh, lin = M.dot(m.w[c], q);
        h += lab(150, y - 6, cn(ctx, c), '', 'start', c);
        h += edge(104, mid, 150, y + 22) + node(`l${c}x`, 150, y, 120, 44, kc(c), `w·x = ${f(lin, 3)}`, `w = (${f(m.w[c][0], 1)}, ${f(m.w[c][1], 1)})`) + lab(285, y + 27, '+');
        h += node(`l${c}b`, 300, y, 120, 44, kc(c), `b = ${f(m.w0[c], 3)}`, '−½μᵀΣ⁻¹μ + log π') + lab(435, y + 27, '=');
        h += node(`l${c}d`, 450, y, 84, 44, 'cl-pu', 'δ', f(ex.delta[c], 3)) + edge(534, y + 22, 556, mid);
      }
      h += out(556, mid - 20, 76);
      const sy = 40 + (K - 1) * rh + 64;
      h += node('sig', 150, sy, 270, 36, 'cl-go', 'one shared covariance Σ', 'every class: the same ellipse shape') + `<path class="cl-e" d="M210 ${sy} L210 ${sy - 20}"/><path class="cl-e" d="M360 ${sy} L360 ${sy - 20}"/>`;
      h += lab(540, sy + 8, 'δ is linear in x,', 's') + lab(540, sy + 22, 'so the boundaries', 's') + lab(540, sy + 36, 'are straight lines', 's');
      H = sy + 48;
    } else if (m.kind === 'tree') {
      const path = ex.path, on = new Set(path.map(n => n.id)), lc = n => n.counts.map(v => f(v, 0)).join(' : '), maj = n => M.argmax(n.counts);
      const q2 = (n) => `${xs(n.feature)} ≤ ${f(n.threshold)}`;
      if (m.leaves <= 16 && m.depth <= 5) {
        let leaves = 0; const pos = new Map();
        (function lay(n, d) { if (!n.left) { pos.set(n.id, { x: leaves++, d }); return; } lay(n.left, d + 1); lay(n.right, d + 1); pos.set(n.id, { x: (pos.get(n.left.id).x + pos.get(n.right.id).x) / 2, d }); })(m.tree, 0);
        const cw = 620 / leaves, X = n => 10 + (pos.get(n.id).x + 0.5) * cw, Y = n => 14 + pos.get(n.id).d * 62, bw = Math.min(100, cw - 6);
        (function edges(n) { if (!n.left) return; [n.left, n.right].forEach(ch => { h += `<path class="cl-e ${on.has(n.id) && on.has(ch.id) ? 'lit' : ''}" d="M${X(n)} ${Y(n) + 34} L${X(ch)} ${Y(ch)}"/>`; if (cw > 34) h += lab((X(n) + X(ch)) / 2 + (ch === n.left ? -10 : 10), (Y(n) + 34 + Y(ch)) / 2, ch === n.left ? 'yes' : 'no', 's'); edges(ch); }); })(m.tree);
        (function nodes(n) { const lit = on.has(n.id) ? 'lit' : 'faint'; if (n.left) { h += node(`t${n.id}`, X(n) - bw / 2, Y(n), bw, 34, 'cl-sl', bw > 70 ? q2(n) : `${xs(n.feature)} ≤ …`, `${n.n} pts`, lit); nodes(n.left); nodes(n.right); } else h += node(`t${n.id}`, X(n) - bw / 2, Y(n), bw, 34, kc(maj(n)), bw > 60 ? lc(n) : MK[maj(n)], 'leaf', lit); })(m.tree);
        H = 14 + 62 * m.depth + 46;
      } else {
        // a deep tree: only the path, with the branch not taken beside each question
        h += lab(170, 16, `the path of ◆ (depth ${m.depth}, ${m.leaves} leaves)`, 'h') + lab(470, 16, 'the branch not taken', 'h');
        path.forEach((n, i) => {
          const y = 26 + i * 44;
          if (i) h += `<path class="cl-e lit" d="M170 ${y - 10} L170 ${y}"/>`;
          if (n.left) { const other = q[n.feature] <= n.threshold ? n.right : n.left; h += node(`t${n.id}`, 60, y, 220, 34, 'cl-sl', `${q2(n)}? ${q[n.feature] <= n.threshold ? 'yes' : 'no'}`, `${n.n} pts · ${lc(n)}`, 'lit') + `<path class="cl-e" d="M280 ${y + 17} L400 ${y + 17}"/>` + node(`t${other.id}`, 400, y, 150, 34, other.left ? 'cl-sl' : kc(maj(other)), other.left ? 'more questions' : 'leaf', `${other.n} pts`, 'faint'); }
          else h += node(`t${n.id}`, 60, y, 220, 34, kc(maj(n)), `leaf: ${lc(n)}`, `${n.n} pts`, 'lit');
        });
        H = 26 + path.length * 44 + 4;
      }
    } else if (m.kind === 'forest') {
      const pt = ex.perTree, T = pt.length, cols = T <= 25 ? 5 : 10, cw = cols === 5 ? 46 : 25, ch = cols === 5 ? 38 : 24, rows = Math.ceil(T / cols);
      h += lab(cols * cw / 2 + 16, 18, `${T} trees, each gives its P(c) at ◆`, 'h') + lab(420, 18, 'average', 'h');
      pt.forEach((p, i) => { const r = Math.floor(i / cols), c = i % cols, v = M.argmax(p); h += node(`tr${i}`, 16 + c * cw, 30 + r * ch, cw - 5, ch - 5, kc(v), cols === 5 ? `T${i + 1}` : '', cols === 5 ? f(p[pred], 2) : null); });
      const gh = 30 + rows * ch, mid = Math.max(110, (30 + gh) / 2), vy = c => mid - K * 25 + c * 50;
      for (let c = 0; c < K; c++) h += edge(16 + cols * cw, mid, 330, vy(c) + 22) + node(`v${c}`, 330, vy(c), 150, 44, kc(c), cn(ctx, c), `${ex.votes[c]} trees · mean ${f(ex.proba[c], 3)}`);
      h += edge(480, mid, 520, mid) + out(520, mid - 20, 100);
      H = Math.max(gh, vy(K - 1) + 50) + 30;
      h += lab(320, H - 10, `Each square is a whole tree grown on a bootstrap sample${cols === 5 ? `; the number is its P(${CLS[pred]})` : ''}. Click one.`, 's');
    } else if (m.kind === 'ada') {
      const R = ex.rounds, amax = Math.max(1e-9, ...R.map(r => r.alpha)), per = R.length <= 40 ? 10 : 20, bw = per === 10 ? 34 : 17, rows = Math.ceil(R.length / per);
      h += lab(per * bw / 2 + 12, 18, `${R.length} small trees in order; bar height = α (its say)`, 'h') + lab(470, 18, 'weighted vote', 'h');
      R.forEach((r, i) => { const x = 12 + (i % per) * bw, y = 30 + Math.floor(i / per) * 46, bh = 6 + 26 * r.alpha / amax;
        h += `<g class="cl-n ${kc(r.c)} ${ctx.sel === (ctx.prefix || '') + 'ab' + i ? 'on' : ''} ${ctx.dim && ctx.dim.has('ab' + i) ? 'dim' : ''}" data-id="${ctx.prefix || ''}ab${i}"><rect x="${x}" y="${y + 34 - bh}" width="${bw - 6}" height="${bh}" rx="3"/>${per === 10 || i % 5 === 4 ? `<text class="s" x="${x + (bw - 6) / 2}" y="${y + 44}" text-anchor="middle">${i + 1}</text>` : ''}</g>`; });
      const mid = Math.max(30 + rows * 23, 30 + K * 23), vy = c => mid - K * 23 + c * 46;
      for (let c = 0; c < K; c++) h += edge(12 + per * bw, mid, 380, vy(c) + 20) + node(`v${c}`, 380, vy(c), 130, 40, kc(c), cn(ctx, c), `Σα = ${f(ex.votes[c], 2)}`);
      h += edge(510, mid, 540, mid) + out(540, mid - 20);
      H = Math.max(30 + rows * 46, vy(K - 1) + 46) + 36;
      h += lab(180, H - 22, 'Each tree asks one or a few questions; its color is its vote at ◆.', 's') + lab(180, H - 8, 'Later trees focus on the points earlier ones got wrong.', 's');
    } else if (m.kind === 'gboost') {
      const C = K === 2 ? 1 : K, show = K === 2 ? 5 : 3;
      if (K === 2) h += lab(320, 18, 'start from the class odds, then each small tree nudges the score F', 'h');
      else h += lab(320, 18, 'one score per class: start from the class shares, then each round of trees nudges every score', 'h');
      const rowY = c => 32 + c * 56;
      for (let c = 0; c < C; c++) {
        const S = ex.steps.map(t => ex.lr * t[c]), rest = sum(S.slice(show)), y = rowY(c), sfx = K === 2 ? '' : '_' + c;
        if (K > 2) h += lab(8, y - 3, cn(ctx, c), '', 'start', c);
        h += node('f0' + sfx, 12, y + (K > 2 ? 4 : 0), 76, 40, 'cl-sl', K === 2 ? 'F₀' : `F₀ ${CLS[c]}`, f(ex.F0[c], 3));
        for (let i = 0; i < Math.min(show, S.length); i++) { const x = 104 + i * 80; h += lab(x - 8, y + 28, '+') + node(`gb${i}${sfx}`, x, y + (K > 2 ? 4 : 0), 70, 40, S[i] >= 0 ? (K === 2 ? kc(1) : kc(c)) : (K === 2 ? kc(0) : 'cl-sl'), `tree ${i + 1}`, (S[i] >= 0 ? '+' : '') + f(S[i], 3)); }
        if (S.length > show) { const x = 104 + show * 80; h += lab(x - 8, y + 28, '+') + node('gbm' + sfx, x, y + (K > 2 ? 4 : 0), 90, 40, 'cl-sl', `trees ${show + 1}–${S.length}`, (rest >= 0 ? '+' : '') + f(rest, 3)); }
        if (K > 2) h += lab(104 + (show + 1) * 80 + 4, y + 28, '=') + node('sum' + sfx, 104 + (show + 1) * 80 + 16, y + 4, 86, 40, kc(c), `F ${CLS[c]}`, f(ex.F[c], 3));
      }
      let top;
      if (K === 2) {
        top = 104;
        h += `<path class="cl-e" d="M320 74 L320 ${top}"/>` + node('sum', 250, top, 140, 44, 'cl-pu', 'F = F₀ + η Σ h', f(ex.F[0], 3)) + edge(390, top + 22, 420, top + 22) + node('sig', 420, top, 90, 44, 'cl-pu', 'σ(F)', `P(B) = ${f(ex.proba[1], 3)}`) + edge(510, top + 22, 540, top + 22) + out(540, top + 2, 88, 40);
        top += 60;
      } else {
        top = rowY(K) + 6;
        h += node('sig', 420, top, 90, 40, 'cl-pu', 'softmax', `P = ${f(ex.proba[pred], 3)}`) + edge(510, top + 20, 540, top + 20) + out(540, top, 88, 40);
        for (let c = 0; c < K; c++) h += edge(104 + (show + 1) * 80 + 58, rowY(c) + 48, 465, top);
        top += 50;
      }
      // the running score after each tree
      const series = []; for (let c = 0; c < C; c++) { let F = ex.F0[c]; const pts = [F]; ex.steps.forEach(t => pts.push(F += ex.lr * t[c])); series.push(pts); }
      const all = series.flat(), lo = Math.min(0, ...all), hi = Math.max(0, ...all), Yv = v => top + 86 - (v - lo) / (hi - lo || 1) * 70, Xv = i => 40 + i * 560 / Math.max(1, series[0].length - 1);
      h += lab(40, top + 8, K === 2 ? 'F after each tree (dashed: F = 0, the boundary)' : 'each class score F after each round (dashed: 0)', 's', 'start') + `<path class="cl-e" style="stroke-dasharray:4 3" d="M40 ${Yv(0)} L600 ${Yv(0)}"/>`;
      series.forEach((pts, c) => { h += `<path d="M${pts.map((v, i) => `${Xv(i).toFixed(1)} ${Yv(v).toFixed(1)}`).join(' L')}" style="fill:none;stroke:var(--p-${['blue', 'orange', 'teal'][K === 2 ? pred : c]});stroke-width:2.2"/>`; });
      H = top + 96;
    } else if (m.kind === 'svm') {
      const P = K === 2 ? 1 : pred, N = K === 2 ? 0 : V().runnerUp(m, q, pred), pr = ex.pairs.find(t => (t.a === P && t.b === N) || (t.a === N && t.b === P));
      const T = pr.terms.slice(0, K === 2 ? 7 : 5), rowH = 28, sy = 30 + T.length * rowH / 2 - 26, mx = Math.max(1e-9, ...T.map(t => Math.abs(t.contrib)));
      const kn = m.hp.kernel === 'rbf' ? 'RBF' : m.hp.kernel === 'poly' ? 'polynomial' : 'linear';
      h += lab(80, 18, `support vectors (top ${T.length} of ${pr.terms.length})`, 'h') + lab(250, 18, `${kn} kernel K(xᵢ, x)`, 'h') + lab(450, 18, K === 2 ? 'decision' : `${CLS[pr.a]} vs ${CLS[pr.b]} machine`, 'h');
      T.forEach((t, j) => { const y = 30 + j * rowH, yi = ctx.Y[ids(m, t.i)]; h += node(`sv${j}`, 12, y, 136, 23, kc(yi), `#${ids(m, t.i)}  αy = ${f(t.coef)}`) + node(`k${j}`, 190, y, 110, 23, 'cl-go', `K = ${f(t.k, 3)}`) + edge(148, y + 11, 190, y + 11) + edge(300, y + 11, 380, sy + 26, false, 0.8 + 5 * Math.abs(t.contrib) / mx, t.contrib >= 0 ? pr.b : pr.a); });
      h += node('sum', 380, sy, 110, 52, 'cl-pu', 'Σ αᵢyᵢK + b', `f = ${f(pr.f, 3)}`);
      if (K === 2) { h += edge(490, sy + 26, 530, sy + 26) + out(530, sy + 6, 96); H = Math.max(30 + T.length * rowH, sy + 60) + 30; h += lab(450, H - 10, `b = ${f(pr.bias, 3)}; ${pr.terms.length - T.length} more terms not drawn`, 's'); }
      else {
        const y0 = Math.max(30 + T.length * rowH, sy + 56) + 24;
        h += lab(200, y0 - 8, 'one machine per pair of classes; each votes', 'h');
        ex.pairs.forEach((t, i) => { const w = t.f > 0 ? t.b : t.a; h += node(`pr${i}`, 12 + i * 150, y0, 136, 40, kc(w), `${CLS[t.a]} vs ${CLS[t.b]}`, `f = ${f(t.f, 2)} → ${CLS[w]}`, t === pr ? 'lit' : ''); });
        const votes = M.zeros(K); ex.pairs.forEach(t => votes[t.f > 0 ? t.b : t.a]++);
        h += `<path class="cl-e" d="M435 ${sy + 52} L435 ${y0 - 22}"/>`;
        h += edge(450, y0 + 20, 470, y0 + 20) + node('vt', 470, y0, 66, 40, 'cl-pu', 'votes', votes.join(' : ')) + edge(536, y0 + 20, 548, y0 + 20) + out(548, y0, 84);
        H = y0 + 56;
      }
    }
    return svg(H, h);
  }

  /* ---------- the order of the step-by-step replay ---------- */
  function seq(m, q) {
    const ex = m.explain(q), K = m.Kt, r = (n, p, s = '') => Array.from({ length: n }, (_, i) => p + i + s), cs = r(K, '');
    switch (m.kind) {
      case 'logreg': { const J = m.names.length, sc = j => (K === 2 ? Math.abs(ex.terms[0][j]) : Math.max(...ex.terms.map(t => Math.abs(t[j])))); const top = [...Array(J).keys()].sort((a, b) => sc(b) - sc(a)).slice(0, 8).sort((a, b) => a - b); return [...top.map(j => 'f' + j), ...(J > 8 ? ['fm'] : []), ...(K === 2 ? ['sum'] : cs.map(c => 's' + c)), 'sig', 'out']; }
      case 'knn': return ['q', ...r(Math.min(12, ex.neighbors.length), 'nb'), ...(ex.neighbors.length > 12 ? ['nbm'] : []), ...cs.map(c => 'v' + c), 'out'];
      case 'gnb': return [0, 1, 2, 3].flatMap(i => cs.map(c => `g${c}_${i}`)).concat(cs.map(c => 'p' + c));
      case 'qda': return [0, 1, 2, 3].flatMap(i => cs.map(c => `qd${c}_${i}`)).concat(cs.map(c => 'p' + c));
      case 'lda': return ['q', 'sig', ...cs.map(c => `l${c}x`), ...cs.map(c => `l${c}b`), ...cs.map(c => `l${c}d`), 'out'];
      case 'tree': return ex.path.map(n => 't' + n.id);
      case 'forest': return [...r(ex.perTree.length, 'tr'), ...cs.map(c => 'v' + c), 'out'];
      case 'ada': return [...r(ex.rounds.length, 'ab'), ...cs.map(c => 'v' + c), 'out'];
      case 'gboost': {
        const n = ex.steps.length;
        if (K === 2) return ['f0', ...r(Math.min(5, n), 'gb'), ...(n > 5 ? ['gbm'] : []), 'sum', 'sig', 'out'];
        return [...cs.map(c => 'f0_' + c), ...[0, 1, 2].filter(i => i < n).flatMap(i => cs.map(c => `gb${i}_${c}`)), ...(n > 3 ? cs.map(c => 'gbm_' + c) : []), ...cs.map(c => 'sum_' + c), 'sig', 'out'];
      }
      case 'svm': { const P = K === 2 ? 1 : CA().predict(m, q), N = K === 2 ? 0 : V().runnerUp(m, q, P), pr = ex.pairs.find(t => (t.a === P && t.b === N) || (t.a === N && t.b === P)); return [...r(Math.min(K === 2 ? 7 : 5, pr.terms.length), '').flatMap(i => ['sv' + i, 'k' + i]), 'sum', ...(K > 2 ? [...r(ex.pairs.length, 'pr'), 'vt'] : []), 'out']; }
    }
    return ['out'];
  }

  /* ---------- the evidence waterfall ---------- */
  function waterfall(m, q, ctx) {
    const W = V().margin(m, q, { y: m.ids ? m.ids.map(i => ctx.Y[i]) : ctx.Y, name: c => CLS[c] });
    const { lab } = kit(ctx), P = ctx.prefix || '';
    const rows = [{ label: W.base[0], v: W.base[1], id: 'wb' }, ...W.items.map((it, j) => ({ label: it.label, v: it.v, id: 'w' + j })), { label: 'total', v: W.total, id: 'wt' }];
    let cum = 0;
    const segs = rows.map((r, j) => { if (j === 0) { cum = r.v; return [0, r.v]; } if (j === rows.length - 1) return [0, r.v]; const a = cum; cum += r.v; return [a, cum]; });
    const lo = Math.min(0, W.thr, ...segs.flat()), hi = Math.max(0, W.thr, ...segs.flat()), X0 = 230, X1 = 568, sx = v => X0 + (v - lo) / (hi - lo || 1) * (X1 - X0), RH = 21, H = 46 + rows.length * RH;
    const col = c => `var(--p-${['blue', 'orange', 'teal'][c]})`;
    let h = lab(10, 14, W.unit + (W.sorted ? ' · largest terms first' : ''), 'h', 'start');
    h += `<line x1="${sx(W.thr)}" y1="20" x2="${sx(W.thr)}" y2="${H - 12}" class="cl-thr"/>` + lab(sx(W.thr), H - 1, `the dividing line (${W.thr})`, 's');
    rows.forEach((r, j) => {
      const y = 24 + j * RH, [a, c] = segs[j], last = j === rows.length - 1, fill = last ? 'var(--ink)' : col(c - a >= 0 ? W.pos : W.neg);
      h += `<g class="cl-w ${ctx.sel === P + r.id ? 'on' : ''}" data-id="${P}${r.id}"><rect class="bg" x="0" y="${y - 2}" width="640" height="${RH}"/>` + `<text class="cl-lb ${last ? '' : 's'}" x="220" y="${y + 12}" text-anchor="end">${(s => (s.length > 34 ? s.slice(0, 33) + '…' : s))(tx(r.label))}</text>` + `<rect x="${Math.min(sx(a), sx(c)).toFixed(1)}" y="${y + 2}" width="${Math.max(1.5, Math.abs(sx(c) - sx(a))).toFixed(1)}" height="${RH - 7}" rx="2" style="fill:${fill}"/>` + lab(Math.max(sx(a), sx(c)) + 4, y + 12, (r.v >= 0 && j && !last ? '+' : '') + f(r.v, 3), 's', 'start') + '</g>';
      if (j && !last) h += `<line x1="${sx(a)}" y1="${y - 3}" x2="${sx(a)}" y2="${y + 2}" class="cl-tick"/>`;
    });
    const tie = Math.abs(W.total - W.thr) < 1e-9;
    const note = `<p class="cl-hint">Bars in the color of ${MK[W.pos]} ${CLS[W.pos]} push toward ${CLS[W.pos]}; bars in the color of ${MK[W.neg]} ${CLS[W.neg]} push toward ${CLS[W.neg]}. ${tie ? 'The total sits exactly on the line: a tie, broken by the lower class.' : `The total lands on the ${W.total > W.thr ? CLS[W.pos] : CLS[W.neg]} side of the dashed line.`}${W.note ? ' ' + W.note : ''}</p>`;
    return svg(H, h) + note;
  }

  /* ---------- the method map ---------- */
  function map(ctx) {
    const { node, lab } = kit(ctx), G = ['cl-sl', 'cl-pu', 'cl-go', 'cl-gr', 'cl-ro'], pos = {};
    let h = '';
    V().MAP.forEach(([g, ms], gi) => {
      const x = 8 + gi * 127;
      h += `<rect class="cl-band ${G[gi]}" x="${x - 3}" y="6" width="122" height="284" rx="8"/>` + `<text class="cl-lb h" x="${x + 58}" y="26" text-anchor="middle" style="fill:var(--c)">${g}</text>`;
      ms.forEach(([k, n1, n2], i) => { const y = 46 + i * 84; pos[k] = [x + 58, y]; h += node(`m_${k}`, x, y, 116, 44, G[gi], n1, n2 || ctx.acc(k), ctx.cur === k ? 'cur' : ''); if (n2) h += lab(x + 58, y + 56, ctx.acc(k), 's'); });
    });
    const sel = ctx.sel && ctx.sel.startsWith('m_') ? ctx.sel.slice(2) : ctx.cur;
    V().LINKS.forEach(([a, b]) => { const [x1, y1] = pos[a], [x2, y2] = pos[b], lit = a === sel || b === sel ? 'lit' : ''; h += x1 === x2 ? `<path class="cl-e ${lit}" d="M${x1} ${y1 + 44} L${x2} ${y2}"/>` : `<path class="cl-e ${lit}" d="M${x1 + 58} ${y1 + 22} C${(x1 + x2) / 2 + 4} ${y1 + 22} ${(x1 + x2) / 2 - 4} ${y2 + 22} ${x2 - 58} ${y2 + 22}"/>`; });
    return svg(296, h);
  }

  /* ---------- Inspector cards ---------- */
  function card(m, q, id, ctx) {
    const C = ctx.C, K = m.Kt, ex = m.explain(q), pred = CA().predict(m, q), N = NAMES(), name = N[m.key];
    const cc = c => C.cls[c], hn = c => `\\text{${CLS[c]}}`, dot = c => `<span class="cl-dot" style="--c:${C.cls[c]}">${MK[c]} ${CLS[c]}</span>`;
    const Yt = m.ids ? m.ids.map(i => ctx.Y[i]) : ctx.Y, Xt = m.ids ? m.ids.map(i => ctx.X[i]) : ctx.X;
    const sid = id || 'out';
    if (/^w[bt\d]/.test(sid)) {
      const W = V().margin(m, q, { y: Yt, name: c => CLS[c] });
      if (sid === 'wb') return { color: C.slate, kicker: 'Evidence · the starting value', title: W.base[0], tex: `${f(W.base[1], 4)}`, body: '<p>Where the score starts before it looks at this place\'s own evidence.</p>' };
      if (sid === 'wt') return { color: cc(pred), kicker: 'Evidence · the total', title: `Total ${f(W.total, 3)}: ${CLS[pred]}`, tex: `\\text{start} + \\sum \\text{bars} = ${f(W.base[1], 3)} + ${f(W.total - W.base[1], 3)} = ${f(W.total, 3)}`, body: `<p>Every method can be read this way: a starting value plus pieces of evidence (the idea behind SHAP values). Here the unit is: ${W.unit}.${W.note ? ' ' + W.note : ''}</p>` };
      const it = W.items[+sid.slice(1)]; if (!it) return null;
      return { color: cc(it.v >= 0 ? W.pos : W.neg), kicker: 'Evidence · one piece', title: tx(it.label), tex: `${it.tex} = ${f(it.v, 4)}`, body: `<p>${Math.abs(it.v) < 1e-12 ? 'Moves neither side of this comparison.' : `Pushes toward ${dot(it.v >= 0 ? W.pos : W.neg)}.`}</p>` };
    }
    if (/^m_/.test(sid)) {
      const k = sid.slice(2), I = V().INFO[k], mm = ctx.fitOf(k);
      return { color: C.slate, kicker: 'Method map', title: N[k], body: `<p>${I[0]}</p>`, tex: I[1],
        rows: [['boundary shape', I[2]], ['accuracy here (default settings)', ctx.acc(k)], ['prediction at ◆', mm && !mm.err ? dot(CA().predict(mm, q)) : '–']].concat(V().LINKS.filter(l => l[0] === k || l[1] === k).map(l => [`related: ${N[l[0] === k ? l[1] : l[0]]}`, l[0] === k ? `→ ${l[2]}` : `← ${l[2]}`])),
        foot: 'Click a method on the map to switch the plane to it. The lines show how the methods are related.' };
    }
    if (sid === 'q') return { color: C.slate, kicker: 'The input', title: 'The place ◆ to classify', tex: `\\mathbf x = (x_1, x_2) = (${f(q[0], 3)},\\ ${f(q[1], 3)})`, body: '<p>Click or drag on the plane to move it. Every number in the diagram is recomputed for the new place.</p>' };
    const decision = (title, tex, body) => ({ color: cc(pred), kicker: `${name} · the decision`, title, tex, body: `<p>${body}</p>` });
    const sm = (z, c) => `\\frac{e^{${f(z[c], 2)}}}{${z.map(v => `e^{${f(v, 2)}}`).join(' + ')}}`;

    if (m.kind === 'logreg') {
      const fj = /^f(\d+)$/.exec(sid);
      if (fj) { const j = +fj[1]; return { color: C.slate, kicker: `${name} · one feature`, title: `Feature ${tx(m.names[j])}`, tex: K === 2 ? `\\phi_{${j + 1}}(\\mathbf x) = ${m.names[j]} = ${f(ex.features[j], 3)},\\quad w_{${j + 1}}\\phi_{${j + 1}} = ${f(m.W[0][j], 2)}\\times${f(ex.features[j], 3)} = ${f(ex.terms[0][j], 3)}` : `\\phi_{${j + 1}}(\\mathbf x) = ${m.names[j]} = ${f(ex.features[j], 3)}`, rows: K === 2 ? null : [['class', 'weight × feature = term']].concat(ex.terms.map((t, c) => [dot(c), `${f(m.W[c][j], 2)} × ${f(ex.features[j], 3)} = ${f(t[j], 3)}`])), body: `<p>${m.degree > 1 ? `Polynomial features up to degree ${m.degree} let a linear model draw a curved boundary.` : 'With degree 1 the features are just x₁ and x₂, so the boundary is straight.'}</p>` }; }
      if (sid === 'fm') { const sc = j => (K === 2 ? Math.abs(ex.terms[0][j]) : Math.max(...ex.terms.map(t => Math.abs(t[j])))), order = [...m.names.keys()].sort((a, b) => sc(b) - sc(a)).slice(8); return { color: C.slate, kicker: `${name} · the other features`, title: `${order.length} smaller terms`, rows: order.map(j => [tx(m.names[j]), K === 2 ? f(ex.terms[0][j], 4) : ex.terms.map(t => f(t[j], 3)).join(' · ')]), body: '<p>The diagram draws the eight largest terms at this place; these are the rest.</p>' }; }
      if (sid === 'sum') return { color: C.purple, kicker: `${name} · the score`, title: 'The weighted sum', tex: `z = w^\\top\\phi(\\mathbf x) + b = ${f(sum(ex.terms[0]), 3)} + (${f(m.b[0], 3)}) = ${f(ex.z[0], 3)}`, body: '<p>Positive z leans toward B, negative toward A. The boundary is where z = 0.</p>' };
      const sj = /^s(\d)$/.exec(sid);
      if (sj) { const c = +sj[1]; return { color: cc(c), kicker: `${name} · the score of one class`, title: `z for ${CLS[c]}`, tex: `z_{${CLS[c]}} = w_{${CLS[c]}}^\\top\\phi(\\mathbf x) + b_{${CLS[c]}} = ${f(sum(ex.terms[c]), 3)} + (${f(m.b[c], 3)}) = ${f(ex.z[c], 3)}`, body: '<p>Each class has its own weights. The largest score wins; softmax turns the scores into probabilities.</p>' }; }
      if (sid === 'sig') return K === 2 ? { color: C.purple, kicker: `${name} · the sigmoid`, title: 'From score to probability', tex: `P(B\\mid\\mathbf x) = \\sigma(z) = \\frac{1}{1+e^{-z}} = \\frac{1}{1+e^{${f(-ex.z[0], 3)}}} = ${f(ex.proba[1], 4)}`, body: '<p>The sigmoid turns any score into a probability between 0 and 1.</p>' }
        : { color: C.purple, kicker: `${name} · softmax`, title: 'From scores to probabilities', tex: `P(${hn(pred)}\\mid\\mathbf x) = ${sm(ex.z, pred)} = ${f(ex.proba[pred], 4)}`, rows: ex.proba.map((p, c) => [dot(c), f(p, 4)]), body: '<p>Softmax makes the probabilities positive and add up to 1; the largest score gets the largest share.</p>' };
      return decision(`Predict ${CLS[pred]}`, K === 2 ? `\\hat y = [\\,P(B\\mid\\mathbf x) \\ge 0.5\\,] = [\\,${f(ex.proba[1], 3)} \\ge 0.5\\,]` : `\\hat y = \\arg\\max_c P(c\\mid\\mathbf x) = ${hn(pred)}`, K === 2 ? 'The 0.5 threshold is the same as asking whether z ≥ 0.' : 'The class with the largest score wins.');
    }
    if (m.kind === 'knn') {
      const nb = ex.neighbors, cnt = M.zeros(K); nb.forEach(t => cnt[t.c]++);
      const nj = /^nb(\d+)$/.exec(sid);
      if (nj) { const t = nb[+nj[1]], p = Xt[t.i]; return { color: cc(t.c), kicker: `${name} · one neighbor`, title: `Neighbor ${+nj[1] + 1}: point #${ids(m, t.i)} (${CLS[t.c]})`, tex: m.metric === 'manhattan' ? `d = |${f(p[0], 3)} - ${f(q[0], 3)}| + |${f(p[1], 3)} - ${f(q[1], 3)}| = ${f(t.d, 4)}` : `d = \\sqrt{(${f(p[0], 3)} - ${f(q[0], 3)})^2 + (${f(p[1], 3)} - ${f(q[1], 3)})^2} = ${f(t.d, 4)}`, rows: [['its vote', m.weights === 'distance' ? `1 / d = ${f(t.w, 3)}` : '1']], body: `<p>All ${Xt.length} distances are computed and sorted; only the k = ${nb.length} smallest matter.</p>` }; }
      if (sid === 'nbm') return { color: C.slate, kicker: `${name} · the other neighbors`, title: `${nb.length - 12} more neighbors`, rows: nb.slice(12).map((t, r) => [`${r + 13}. ${dot(t.c)} #${ids(m, t.i)}`, `d = ${f(t.d, 3)}`]) };
      const vj = /^v(\d)$/.exec(sid);
      if (vj) { const c = +vj[1]; return { color: cc(c), kicker: `${name} · the vote`, title: `${CLS[c]}: ${m.weights === 'distance' ? `weight ${f(sum(nb.filter(t => t.c === c).map(t => t.w)), 3)}` : `${cnt[c]} of ${nb.length}`}`, tex: `P(${hn(c)}\\mid\\mathbf x) = ${f(ex.proba[c], 4)}`, body: `<p>${m.weights === 'distance' ? 'Each neighbor votes with weight 1 / distance, so close neighbors count more.' : 'Each of the k neighbors has one vote.'}</p>` }; }
      return decision(`${cnt.map((v, c) => `${v} ${CLS[c]}`).join(', ')}`, `\\hat y = \\arg\\max_c \\sum_{i\\in N_{${nb.length}}(\\mathbf x)} w_i\\,[y_i = c] = ${hn(pred)}`, 'Small k follows single points (and their noise); large k smooths the boundary.');
    }
    if (m.kind === 'gnb') {
      const gm = /^g(\d)_(\d)$/.exec(sid), pj = /^p(\d)$/.exec(sid);
      if (gm) { const c = +gm[1], i = +gm[2];
        if (i === 0) return { color: cc(c), kicker: `${name} · the prior`, title: `Prior of ${CLS[c]}`, tex: `\\log \\pi_{${CLS[c]}} = \\log ${f(m.prior[c], 3)} = ${f(ex.logPrior[c], 3)}`, body: '<p>The share of training points in this class.</p>' };
        if (i === 3) return { color: C.purple, kicker: `${name} · combine`, title: `Add the logs for ${CLS[c]}`, tex: `${f(ex.logPrior[c], 3)} + (${f(ex.ll[c][0], 3)}) + (${f(ex.ll[c][1], 3)}) = ${f(ex.joint[c], 3)}`, body: '<p>Adding logs is multiplying probabilities; independence is what lets the two features simply add.</p>' };
        const j = i - 1; return { color: cc(c), kicker: `${name} · one likelihood`, title: `How typical is ${xs(j)} for ${CLS[c]}?`, tex: [`\\log p(x_${j + 1}\\mid c) = -\\tfrac12\\log(2\\pi\\sigma^2) - \\frac{(x_${j + 1}-\\mu)^2}{2\\sigma^2},\\quad \\mu = ${f(m.mu[c][j], 3)},\\ \\sigma^2 = ${f(m.va[c][j], 4)}`, `= ${f(ex.ll[c][j], 3)}`], body: '<p>Each class has its own mean and variance for each feature, estimated from its training points.</p>' }; }
      if (pj) { const c = +pj[1]; return { color: cc(c), kicker: `${name} · Bayes' rule`, title: `P(${CLS[c]} | x)`, tex: `P(${hn(c)}\\mid\\mathbf x) = ${sm(ex.joint, c)} = ${f(ex.proba[c], 4)}`, body: '<p>Softmax of the joint log probabilities is exactly Bayes\' rule, with the evidence as the denominator.</p>' }; }
      return decision(`Largest posterior: ${CLS[pred]}`, `\\hat y = \\arg\\max_c\\ \\log\\pi_c + \\log p(x_1\\mid c) + \\log p(x_2\\mid c) = ${hn(pred)}`, 'The class whose prior and likelihoods add up to the most wins.');
    }
    if (m.kind === 'lda') {
      const lm = /^l(\d)([xbd])$/.exec(sid);
      if (sid === 'sig') return { color: C.gold, kicker: `${name} · the shared covariance`, title: 'One Σ for every class', tex: `\\Sigma = \\begin{bmatrix}${f(m.Sigma[0][0], 4)} & ${f(m.Sigma[0][1], 4)}\\\\ ${f(m.Sigma[1][0], 4)} & ${f(m.Sigma[1][1], 4)}\\end{bmatrix}`, body: '<p>Pooled from all classes. Because the classes share it, the terms in x² cancel and every score is linear in x.</p>' };
      if (lm) { const c = +lm[1], lin = M.dot(m.w[c], q);
        if (lm[2] === 'x') return { color: cc(c), kicker: `${name} · the linear term`, title: `w·x for ${CLS[c]}`, tex: [`w_{${CLS[c]}} = \\Sigma^{-1}\\mu_{${CLS[c]}} = (${f(m.w[c][0], 3)},\\ ${f(m.w[c][1], 3)}),\\quad \\mu_{${CLS[c]}} = (${f(m.mu[c][0], 3)},\\ ${f(m.mu[c][1], 3)})`, `w^\\top\\mathbf x = ${f(m.w[c][0], 3)}\\times${f(q[0], 3)} + ${f(m.w[c][1], 3)}\\times${f(q[1], 3)} = ${f(lin, 4)}`], body: '<p>The class mean, seen through the shared covariance, becomes a weight vector. Places along it score high for this class.</p>' };
        if (lm[2] === 'b') return { color: cc(c), kicker: `${name} · the offset`, title: `b for ${CLS[c]}`, tex: `b = -\\tfrac12\\mu^\\top\\Sigma^{-1}\\mu + \\log\\pi = ${f(m.w0[c] - Math.log(m.prior[c]), 4)} + (${f(Math.log(m.prior[c]), 4)}) = ${f(m.w0[c], 4)}`, body: '<p>The first part keeps far-away means from winning everywhere; the prior favors larger classes a little.</p>' };
        return { color: cc(c), kicker: `${name} · the score`, title: `δ for ${CLS[c]}`, tex: `\\delta_{${CLS[c]}}(\\mathbf x) = w^\\top\\mathbf x + b = ${f(lin, 4)} + (${f(m.w0[c], 4)}) = ${f(ex.delta[c], 4)}`, body: '<p>The class with the largest δ wins; softmax of the scores gives the probabilities.</p>' }; }
      return decision(`Largest score: ${CLS[pred]}`, `\\delta_c(\\mathbf x) = \\mathbf x^\\top\\Sigma^{-1}\\mu_c - \\tfrac12\\mu_c^\\top\\Sigma^{-1}\\mu_c + \\log\\pi_c:\\ ${ex.delta.map((v, c) => `\\delta_{${CLS[c]}} = ${f(v, 3)}`).join(',\\ ')}`, 'All classes share one covariance Σ, so the quadratic terms cancel and the boundaries are straight lines.');
    }
    if (m.kind === 'qda') {
      const qm = /^qd(\d)_(\d)$/.exec(sid), pm = /^p(\d)$/.exec(sid);
      if (qm) { const c = +qm[1], i = +qm[2], pr = ex.parts[c], S = m.Sigma[c], mu = m.mu[c];
        if (i === 0) return { color: cc(c), kicker: `${name} · the size of the class`, title: `−½ log|Σ| for ${CLS[c]}`, tex: [`|\\Sigma_{${CLS[c]}}| = ${f(S[0][0], 4)}\\times${f(S[1][1], 4)} - (${f(S[0][1], 4)})^2 = ${f(Math.exp(pr.logdet), 5)}`, `-\\tfrac12\\log|\\Sigma_{${CLS[c]}}| = ${f(-0.5 * pr.logdet, 4)}`], body: '<p>A wide class spreads its probability thin, so it pays a price here; a tight class gets a bonus.</p>' };
        if (i === 1) return { color: cc(c), kicker: `${name} · the distance`, title: `How far is ◆ from the mean of ${CLS[c]}?`, tex: [`d^2 = (\\mathbf x-\\mu)^\\top\\Sigma^{-1}(\\mathbf x-\\mu),\\quad \\mu = (${f(mu[0], 3)},\\ ${f(mu[1], 3)})`, `d^2 = ${f(pr.maha, 4)},\\qquad -\\tfrac12 d^2 = ${f(-0.5 * pr.maha, 4)}`], body: '<p>The distance in standard deviations along the class\'s own ellipse (the Mahalanobis distance). It is usually the main term.</p>' };
        if (i === 2) return { color: cc(c), kicker: `${name} · the prior`, title: `log π for ${CLS[c]}`, tex: `\\log\\pi = \\log ${f(m.prior[c], 3)} = ${f(pr.logPrior, 4)}`, body: '<p>The share of training points in this class.</p>' };
        return { color: C.purple, kicker: `${name} · the score`, title: `δ for ${CLS[c]}`, tex: `\\delta_{${CLS[c]}} = ${f(-0.5 * pr.logdet, 3)} + (${f(-0.5 * pr.maha, 3)}) + (${f(pr.logPrior, 3)}) = ${f(ex.delta[c], 4)}`, body: '<p>The log of prior × Gaussian density, up to a constant all classes share.</p>' }; }
      if (pm) { const c = +pm[1]; return { color: cc(c), kicker: `${name} · the probability`, title: `P(${CLS[c]} | x)`, tex: `P(${hn(c)}\\mid\\mathbf x) = ${sm(ex.delta, c)} = ${f(ex.proba[c], 4)}`, body: '<p>Softmax of the scores is Bayes\' rule.</p>' }; }
      return decision(`Largest score: ${CLS[pred]}`, [`\\delta_c = -\\tfrac12\\log|\\Sigma_c| - \\tfrac12 d_c^2 + \\log\\pi_c`, ex.parts.map((p, c) => `d^2_{${CLS[c]}} = ${f(p.maha, 3)}`).join(',\\ ')], 'd² is measured in standard deviations along each class\'s own ellipse.');
    }
    if (m.kind === 'tree') {
      const crit = m.hp && m.hp.criterion === 'entropy' ? 'entropy' : 'Gini impurity', nid = /^t(\d+)$/.exec(sid);
      const find = (t, i) => (t.id === i ? t : t.left && (find(t.left, i) || find(t.right, i)));
      const n = nid ? find(m.tree, +nid[1]) : null;
      if (n && n.left) { const v = q[n.feature], goes = v <= n.threshold, u = ctx.unit(n.feature, n.threshold); return { color: C.slate, kicker: `${name} · a question`, title: `Is ${xs(n.feature)} ≤ ${f(n.threshold, 3)}?`, tex: [`x_${n.feature + 1} = ${f(v, 3)} ${goes ? '\\le' : '>'} ${f(n.threshold, 3)} \\;\\Rightarrow\\; \\text{${goes ? 'yes, go left' : 'no, go right'}}`, `\\text{gain} = ${f(n.impurity, 3)} - ${f(n.after, 3)} = ${f(n.gain, 3)}`], rows: [['points here', n.n], ['class counts', n.counts.map((v, c) => `${CLS[c]} ${f(v, 0)}`).join(' · ')]].concat(u ? [['in the table', u]] : []), body: `<p>Training chose this feature and threshold because together they lowered the ${crit} the most.</p>` }; }
      if (n) { const t = sum(n.counts); return { color: cc(M.argmax(n.counts)), kicker: `${name} · a leaf`, title: `Leaf with ${n.n} points`, tex: `P(c\\mid\\text{leaf}) = \\frac{n_c}{n}:\\ ${n.counts.map((v, c) => `${CLS[c]}\\ \\tfrac{${f(v, 0)}}{${f(t, 0)}}`).join(',\\ ')}`, body: '<p>The purple box on the plane is the leaf of ◆; a leaf predicts the share of each class among its training points.</p>' }; }
      const lf = ex.path[ex.path.length - 1]; return decision(`Majority in the leaf: ${CLS[pred]}`, `\\hat y = \\arg\\max_c n_c = ${hn(pred)}\\quad (${lf.counts.map(v => f(v, 0)).join(' : ')})`, 'The path through the tree is lit in the diagram; the leaf is outlined on the plane.');
    }
    if (m.kind === 'forest') {
      const tm = /^tr(\d+)$/.exec(sid), T = ex.perTree.length;
      if (tm) { const i = +tm[1], p = ex.perTree[i], path = CA().leafOf(m.trees[i].tree, q); return { color: cc(M.argmax(p)), kicker: `${name} · one tree`, title: `Tree ${i + 1} says ${CLS[M.argmax(p)]}`, tex: `P_{${i + 1}}(c\\mid\\mathbf x):\\ ${p.map((v, c) => `${CLS[c]}\\ ${f(v, 3)}`).join(',\\ ')}`, rows: path.slice(0, -1).map(nd => [`${xs(nd.feature)} ≤ ${f(nd.threshold, 3)}?`, q[nd.feature] <= nd.threshold ? 'yes' : 'no']), body: '<p>Each tree saw a different bootstrap sample and random features at its splits, so the trees disagree; averaging cancels much of their noise.</p>' }; }
      const vj = /^v(\d)$/.exec(sid);
      if (vj) { const c = +vj[1]; return { color: cc(c), kicker: `${name} · the average`, title: `${ex.votes[c]} of ${T} trees say ${CLS[c]}`, tex: `P(${hn(c)}\\mid\\mathbf x) = \\frac{1}{${T}}\\sum_t P_t(${hn(c)}\\mid\\mathbf x) = ${f(ex.proba[c], 4)}`, body: '<p>The forest averages the trees\' probabilities (as scikit-learn does), not just their votes.</p>' }; }
      return decision(`Average probability: ${CLS[pred]}`, `P(c\\mid\\mathbf x) = \\frac{1}{${T}}\\sum_{t=1}^{${T}} P_t(c\\mid\\mathbf x):\\ ${ex.proba.map((v, c) => `${CLS[c]}\\ ${f(v, 3)}`).join(',\\ ')}`, 'The class with the largest average wins.');
    }
    if (m.kind === 'ada') {
      const am = /^ab(\d+)$/.exec(sid), lr = m.hp ? m.hp.lr : 1;
      if (am) { const i = +am[1], r = ex.rounds[i], nd = CA().leafOf(r.tree, q)[0];
        const tex = r.err <= 0 ? `\\varepsilon = 0 \\Rightarrow \\alpha_{${i + 1}} = 1\\ \\text{(a perfect tree; boosting stops)}` : `\\alpha_{${i + 1}} = \\eta\\Big(\\log\\frac{1-\\varepsilon}{\\varepsilon} + \\log(K-1)\\Big) = ${f(lr, 2)}\\Big(\\log\\frac{1-${f(r.err, 4)}}{${f(r.err, 4)}} + \\log ${K - 1}\\Big) = ${f(r.alpha, 4)}`;
        return { color: cc(r.c), kicker: `${name} · round ${i + 1}`, title: `Votes ${CLS[r.c]} with α = ${f(r.alpha, 3)}`, tex, rows: (nd.left ? [['first question', `${xs(nd.feature)} ≤ ${f(nd.threshold, 3)}?`], ['at ◆', q[nd.feature] <= nd.threshold ? 'yes' : 'no']] : []).concat([['weighted error ε', f(r.err, 4)]]), body: '<p>ε is measured with this round\'s point weights, which were raised on the points earlier trees got wrong. A lower ε earns a larger say.</p>' }; }
      const vj = /^v(\d)$/.exec(sid);
      if (vj) { const c = +vj[1]; return { color: cc(c), kicker: `${name} · the total say`, title: `Total say for ${CLS[c]}`, tex: `v_{${CLS[c]}} = \\sum_{m:\\,h_m(\\mathbf x) = ${CLS[c]}} \\alpha_m = ${f(ex.votes[c], 4)}`, rows: [[`rounds voting ${CLS[c]}`, ex.rounds.filter(r => r.c === c).length]], body: '<p>Not every tree counts the same: the bar heights in the diagram are their α.</p>' }; }
      return decision(`A weighted vote: ${CLS[pred]}`, `v_c = \\sum_m \\alpha_m [h_m(\\mathbf x) = c]:\\ ${ex.votes.map((v, c) => `${CLS[c]}\\ ${f(v, 3)}`).join(',\\ ')}`, 'The class with the largest total say wins.');
    }
    if (m.kind === 'gboost') {
      const g = /^(f0|gb(\d+)|gbm|sum)(?:_(\d))?$/.exec(sid), c = g && g[3] != null ? +g[3] : (K === 2 ? 0 : pred), S = ex.steps.map(t => t[c]), show = K === 2 ? 5 : 3;
      const cl = K === 2 ? '' : `_{${CLS[c]}}`;
      if (g && g[1] === 'f0') return { color: C.slate, kicker: `${name} · the start`, title: 'The starting score', tex: K === 2 ? `F_0 = \\log\\frac{n_B}{n_A} = ${f(ex.F0[0], 4)}` : `F_{0,${CLS[c]}} = \\log\\frac{n_{${CLS[c]}}}{n} = ${f(ex.F0[c], 4)}`, body: '<p>Before any tree, every place gets the log of the class shares.</p>' };
      if (g && g[2] != null) { const i = +g[2]; return { color: K === 2 ? cc(S[i] >= 0 ? 1 : 0) : cc(c), kicker: `${name} · tree ${i + 1}`, title: K === 2 ? `Nudge toward ${S[i] >= 0 ? 'B' : 'A'}` : `Nudge the score of ${CLS[c]} ${S[i] >= 0 ? 'up' : 'down'}`, tex: `\\eta\\,h_{${i + 1}}${cl}(\\mathbf x) = ${f(ex.lr, 2)}\\times${f(S[i], 4)} = ${f(ex.lr * S[i], 4)}`, body: `<p>Tree ${i + 1} was fitted to the residuals y − p left by the trees before it; its leaf value is one Newton step on the log loss.</p>` }; }
      if (g && g[1] === 'gbm') return { color: C.slate, kicker: `${name} · the rest`, title: `Trees ${show + 1} to ${S.length}`, tex: `\\eta\\sum_{m=${show + 1}}^{${S.length}} h_m${cl}(\\mathbf x) = ${f(ex.lr * sum(S.slice(show)), 4)}`, body: '<p>Later trees make smaller and smaller corrections; the curve under the diagram flattens.</p>' };
      if (g && g[1] === 'sum') return { color: K === 2 ? C.purple : cc(c), kicker: `${name} · the score`, title: 'Add everything up', tex: `F${cl}(\\mathbf x) = F_0${cl} + \\eta\\sum_m h_m${cl}(\\mathbf x) = ${f(ex.F0[c], 3)} + (${f(ex.F[c] - ex.F0[c], 3)}) = ${f(ex.F[c], 4)}`, body: K === 2 ? '<p>F is a log-odds: positive leans toward B.</p>' : '<p>One score per class; softmax compares them.</p>' };
      if (sid === 'sig') return K === 2 ? { color: C.purple, kicker: `${name} · the probability`, title: 'From score to probability', tex: `P(B\\mid\\mathbf x) = \\sigma(F) = \\frac{1}{1 + e^{${f(-ex.F[0], 3)}}} = ${f(ex.proba[1], 4)}`, body: '<p>The same sigmoid as logistic regression: boosting builds the score from trees instead of a weighted sum of features.</p>' }
        : { color: C.purple, kicker: `${name} · softmax`, title: 'From scores to probabilities', tex: `P(${hn(pred)}\\mid\\mathbf x) = ${sm(ex.F, pred)} = ${f(ex.proba[pred], 4)}`, rows: ex.proba.map((p, k) => [dot(k), f(p, 4)]) };
      return decision(`A sum of small trees: ${CLS[pred]}`, K === 2 ? `F(\\mathbf x) = ${f(ex.F[0], 3)},\\quad P(B\\mid\\mathbf x) = \\sigma(F) = ${f(ex.proba[1], 3)}` : `F:\\ ${ex.F.map((v, k) => `${CLS[k]}\\ ${f(v, 3)}`).join(',\\ ')}`, 'Each tree was fitted to the residuals of the trees before it.');
    }
    if (m.kind === 'svm') {
      const P = K === 2 ? 1 : pred, Nn = K === 2 ? 0 : V().runnerUp(m, q, pred), pr = ex.pairs.find(t => (t.a === P && t.b === Nn) || (t.a === Nn && t.b === P)), hp = m.hp || {};
      const km = /^(sv|k)(\d+)$/.exec(sid);
      if (km) { const t = pr.terms[+km[2]], xi = Xt[t.i], d2 = (xi[0] - q[0]) ** 2 + (xi[1] - q[1]) ** 2, dp = xi[0] * q[0] + xi[1] * q[1];
        const kt = hp.kernel === 'rbf' ? `K(\\mathbf x_i, \\mathbf x) = e^{-\\gamma\\lVert \\mathbf x_i - \\mathbf x\\rVert^2} = e^{-${f(hp.gamma, 3)}\\times ${f(d2, 4)}} = ${f(t.k, 4)}` : hp.kernel === 'poly' ? `K(\\mathbf x_i, \\mathbf x) = (\\gamma\\,\\mathbf x_i^\\top\\mathbf x + 1)^{${hp.degree}} = (${f(hp.gamma, 3)}\\times${f(dp, 4)} + 1)^{${hp.degree}} = ${f(t.k, 4)}` : `K(\\mathbf x_i, \\mathbf x) = \\mathbf x_i^\\top\\mathbf x = ${f(t.k, 4)}`;
        return { color: C.gold, kicker: `${name} · the kernel`, title: `Similarity to support vector #${ids(m, t.i)}`, tex: [kt, `\\alpha_i y_i\\,K = ${f(t.coef, 3)}\\times${f(t.k, 3)} = ${f(t.contrib, 4)}`], rows: [['α', f(Math.abs(t.coef), 3) + (t.bound ? ' (at the cap C)' : '')], ['class', dot(Yt[t.i])]], body: '<p>Only points with α > 0 (the support vectors, ringed on the plane) appear in the sum. Similar ones dominate.</p>' }; }
      if (sid === 'sum') return { color: C.purple, kicker: `${name} · the decision function`, title: K === 2 ? 'A weighted sum of similarities' : `The ${CLS[pr.a]}-vs-${CLS[pr.b]} machine`, tex: `f(\\mathbf x) = \\sum_i \\alpha_i y_i K(\\mathbf x_i,\\mathbf x) + b = ${f(pr.f - pr.bias, 3)} + (${f(pr.bias, 3)}) = ${f(pr.f, 3)}`, body: `<p>f > 0 means ${CLS[pr.b]}, f < 0 means ${CLS[pr.a]}.${K === 2 ? ' The boundary is f = 0; the margin lines are f = ±1.' : ''}</p>` };
      const pj = /^pr(\d)$/.exec(sid);
      if (pj) { const t = ex.pairs[+pj[1]]; return { color: cc(t.f > 0 ? t.b : t.a), kicker: `${name} · one pair`, title: `${CLS[t.a]} vs ${CLS[t.b]}: ${CLS[t.f > 0 ? t.b : t.a]}`, tex: `f_{${CLS[t.a]}${CLS[t.b]}}(\\mathbf x) = ${f(t.f, 3)}`, body: `<p>This machine was trained only on the points of ${CLS[t.a]} and ${CLS[t.b]}; it has ${t.terms.length} support vectors.</p>` }; }
      if (sid === 'vt') { const v = M.zeros(K); ex.pairs.forEach(t => v[t.f > 0 ? t.b : t.a]++); return { color: C.purple, kicker: `${name} · one-vs-one`, title: 'Count the votes', tex: v.map((n, c) => `${CLS[c]}: ${n}`).join(',\\ '), body: '<p>The class with the most wins is predicted; in a three-way tie, the lower class (as in LIBSVM).</p>' }; }
      return decision(K === 2 ? `f ${pr.f > 0 ? '> 0' : '≤ 0'}: ${CLS[pred]}` : `Most pair wins: ${CLS[pred]}`, K === 2 ? `\\hat y = \\operatorname{sign} f(\\mathbf x) = \\operatorname{sign}(${f(pr.f, 3)})` : `\\hat y = \\arg\\max_c \\#\\{\\text{pairs won by } c\\}`, 'An SVM gives a score, not a probability; the shading on the plane is only a picture of the score.');
    }
    return { title: name };
  }

  // the boxes a model's diagram can hold (to keep a selection only while it exists)
  const has = (m, q, id) => { if (!id || id === 'out' || id === 'q' || /^w[bt\d]/.test(id) || /^m_/.test(id)) return true; const s = diagram(m, q, { X: [], Y: [], name: c => CLS[c], unit: () => '' }); return s.includes(`data-id="${id}"`); };

  const CSS = `.cl-svg{width:100%;height:auto;display:block}
.cl-n{cursor:pointer}.cl-n rect{fill:color-mix(in srgb,var(--c) 11%,var(--surface));stroke:var(--c);stroke-width:1.4}
.cl-n:hover rect{fill:color-mix(in srgb,var(--c) 24%,var(--surface))}.cl-n.on rect{fill:color-mix(in srgb,var(--c) 32%,var(--surface));stroke-width:3}
.cl-n.lit rect,.cl-n.cur rect{stroke-width:2.6}.cl-n.faint{opacity:.45}.cl-n.dim{opacity:.18}
.cl-n text,.cl-lb{fill:var(--ink);font:600 12px var(--ui)}.cl-n text.s,.cl-lb.s{fill:var(--ink-2);font:500 10.5px var(--mono)}
.cl-lb.h{font:600 11px var(--head);letter-spacing:.08em;text-transform:uppercase;fill:var(--ink-2)}
.cl-e{stroke:var(--ink-2);stroke-width:1.2;fill:none;opacity:.55}.cl-e.lit{stroke:var(--ink);stroke-width:2.6;opacity:1}
.cl-band{fill:color-mix(in srgb,var(--c) 8%,transparent);stroke:none}
.cl-k0{--c:var(--p-blue)}.cl-k1{--c:var(--p-orange)}.cl-k2{--c:var(--p-teal)}.cl-sl{--c:var(--p-slate)}.cl-pu{--c:var(--p-purple)}.cl-go{--c:var(--p-gold)}.cl-gr{--c:var(--p-green)}.cl-ro{--c:var(--p-rose)}
.cl-w{cursor:pointer}.cl-w rect.bg{fill:transparent}.cl-w:hover rect.bg,.cl-w.on rect.bg{fill:color-mix(in srgb,var(--p-purple) 10%,transparent)}
.cl-thr{stroke:var(--ink);stroke-dasharray:4 3;stroke-width:1.2}.cl-tick{stroke:var(--ink-2);stroke-width:1}
.cl-hint{font-size:.82em;color:var(--ink-2);margin:.3em 0 .5em;line-height:1.4}`;

  window.PG.clviews = { diagram, waterfall, map, card, seq, has, CSS };
})();
