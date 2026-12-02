/* Chapter 13 simulations (Section 13.3, Embeddings and vector search).
   c13cmap   a toy 2-D embedding map: drag a query and compare the top-k by dot product, cosine and distance
   c13civf   an IVF index: k-means cells, nprobe, recall@10 and the number of distances computed
   c13chnsw  greedy search down the layers of a small HNSW-style graph, hop by hop (animation)
   Contract: Widgets.NAME(el, ctx) -> { redraw(), onSlide?(), destroy?() }
   Pure logic lives in W.c13clib so it can be tested with node. */
(function () {
  'use strict';
  const root = typeof window !== 'undefined' ? window : globalThis;
  const W = (root.Widgets = root.Widgets || {});
  let uid = 0;

  /* ---------------- pure logic ---------------- */
  function rng(seed) {   // mulberry32: same numbers on every page load
    let a = seed >>> 0;
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function gauss(r) { const u = 1 - r(), v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
  const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);
  const norm = a => Math.sqrt(dot(a, a));
  const cosine = (a, b) => dot(a, b) / (norm(a) * norm(b));
  const dist2 = (a, b) => a.reduce((s, v, i) => s + (v - b[i]) * (v - b[i]), 0);
  const unit = a => { const n = norm(a); return a.map(v => v / n); };

  // Score of x for query q under a measure; larger is closer for every measure (distance is negated).
  function score(q, x, measure) {
    if (measure === 'dot') return dot(q, x);
    if (measure === 'cos') return cosine(q, x);
    return -Math.sqrt(dist2(q, x));
  }
  // Indices of the k best points for query q. normalize: compare directions only (all vectors scaled to length 1).
  function topK(q, pts, k, measure, normalize) {
    const qq = normalize ? unit(q) : q;
    const s = pts.map((p, i) => [score(qq, normalize ? unit(p) : p, measure), i]);
    s.sort((a, b) => b[0] - a[0] || a[1] - b[1]);
    return s.slice(0, k).map(t => t[1]);
  }

  // Toy phrases: [label, topic, angle in degrees, length]. Hand-placed, illustrative positions only.
  const TOPICS = [{ name: 'money', c: 'p-gold' }, { name: 'weather', c: 'p-blue' }, { name: 'food', c: 'p-green' }, { name: 'pets', c: 'p-purple' }];
  const PHRASES = [
    ['stocks fell', 0, 22, 1.55], ['rates rise', 0, 30, 0.95], ['savings account', 0, 17, 0.55], ['bank fee', 0, 34, 1.25],
    ['storm warning', 1, 64, 1.5], ['rain tomorrow', 1, 72, 0.85], ['sunny, warm', 1, 60, 0.5], ['heat wave', 1, 77, 1.2],
    ['banana bread', 2, 108, 1.3], ['fruit salad', 2, 116, 0.75], ['ripe avocados', 2, 103, 1.48], ['apple pie', 2, 121, 0.45],
    ['cat sleeps', 3, 150, 1.0], ['puppy tips', 3, 146, 1.55], ['kitten', 3, 160, 0.42], ['dog chewed shoe', 3, 162, 1.05]
  ];
  const PHRASE_PTS = PHRASES.map(p => { const a = p[2] * Math.PI / 180; return [p[3] * Math.cos(a), p[3] * Math.sin(a)]; });

  // IVF data: clustered 2-D points in the unit square (blobs plus some background).
  function ivfData(seed, n) {
    const r = rng(seed), blobs = [];
    for (let b = 0; b < 14; b++) blobs.push([0.08 + 0.84 * r(), 0.08 + 0.84 * r(), 0.025 + 0.05 * r()]);
    const pts = [];
    for (let i = 0; i < n; i++) {
      if (r() < 0.15) { pts.push([r(), r()]); continue; }
      const b = blobs[Math.floor(r() * blobs.length)];
      pts.push([Math.min(1, Math.max(0, b[0] + b[2] * gauss(r))), Math.min(1, Math.max(0, b[1] + b[2] * gauss(r)))]);
    }
    return pts;
  }
  // The same points stretched to a rectangle of width A and height 1, so the canvas can use one scale for both axes.
  const ivfPoints = (seed, n, A) => ivfData(seed, n).map(p => [p[0] * A, p[1]]);
  // Lloyd's k-means with a seeded start (K distinct data points). Returns centroids, each point's cell, and the cells.
  function kmeans(pts, K, seed, iters) {
    const r = rng(seed), n = pts.length, idx = [...Array(n).keys()];
    for (let i = n - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [idx[i], idx[j]] = [idx[j], idx[i]]; }
    let cent = idx.slice(0, K).map(i => pts[i].slice());
    const assign = new Array(n).fill(-1);
    for (let it = 0; it < (iters || 20); it++) {
      let moved = false;
      for (let i = 0; i < n; i++) {
        let best = 0, bd = Infinity;
        for (let c = 0; c < K; c++) { const d = dist2(pts[i], cent[c]); if (d < bd) { bd = d; best = c; } }
        if (assign[i] !== best) { moved = true; assign[i] = best; }
      }
      if (!moved) break;
      const sum = cent.map(() => [0, 0, 0]);
      for (let i = 0; i < n; i++) { const s = sum[assign[i]]; s[0] += pts[i][0]; s[1] += pts[i][1]; s[2]++; }
      cent = cent.map((c, k) => sum[k][2] ? [sum[k][0] / sum[k][2], sum[k][1] / sum[k][2]] : c);
    }
    // final assignment to the final centroids, so every point sits in its nearest centroid's cell
    for (let i = 0; i < n; i++) {
      let best = 0, bd = Infinity;
      for (let c = 0; c < K; c++) { const d = dist2(pts[i], cent[c]); if (d < bd) { bd = d; best = c; } }
      assign[i] = best;
    }
    const cells = cent.map(() => []);
    assign.forEach((c, i) => cells[c].push(i));
    return { cent, assign, cells };
  }
  // Exact top-k by Euclidean distance (brute force): n distance computations.
  function bruteK(pts, q, k) {
    return pts.map((p, i) => [dist2(p, q), i]).sort((a, b) => a[0] - b[0] || a[1] - b[1]).slice(0, k).map(t => t[1]);
  }
  // IVF search: compare q with every centroid (K distances), scan the nprobe nearest cells, keep the k best.
  function ivfSearch(pts, km, q, nprobe, k) {
    const K = km.cent.length;
    const order = km.cent.map((c, i) => [dist2(c, q), i]).sort((a, b) => a[0] - b[0] || a[1] - b[1]).map(t => t[1]);
    const probed = order.slice(0, Math.min(nprobe, K));
    const cand = [];
    probed.forEach(c => km.cells[c].forEach(i => cand.push([dist2(pts[i], q), i])));
    cand.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    return { found: cand.slice(0, k).map(t => t[1]), probed, scanned: cand.length, ops: K + cand.length };
  }
  function recallAt(found, truth) { const s = new Set(truth); return found.filter(i => s.has(i)).length / truth.length; }
  // Average recall@k and distance computations over a fixed, seeded set of queries near the data.
  function ivfAverage(pts, km, nprobe, k, nq, seed) {
    const r = rng(seed); let rec = 0, ops = 0;
    for (let t = 0; t < nq; t++) {
      const p = pts[Math.floor(r() * pts.length)], q = [p[0] + 0.03 * gauss(r), p[1] + 0.03 * gauss(r)];
      const res = ivfSearch(pts, km, q, nprobe, k);
      rec += recallAt(res.found, bruteK(pts, q, k)); ops += res.ops;
    }
    return { recall: rec / nq, ops: ops / nq };
  }

  // A small HNSW-style graph. Each point gets a top layer drawn at random (higher layers exponentially rarer),
  // layers are nested, and on each layer a point is linked to its m nearest points of that layer (both ways).
  // (The real algorithm inserts points one at a time and prunes links; the layered shape is the same.)
  function hnswBuild(seed, n, opts) {
    const o = Object.assign({ M: 4, maxL: 2, m: [5, 3, 2] }, opts || {});
    const r = rng(seed), mL = 1 / Math.log(o.M);
    const pts = [], level = [];
    for (let i = 0; i < n; i++) {
      pts.push([0.04 + 0.92 * r(), 0.06 + 0.88 * r()]);
      level.push(Math.min(o.maxL, Math.floor(-Math.log(1 - r()) * mL)));
    }
    const top = Math.max(...level);
    const layers = [], adj = [];
    for (let L = 0; L <= top; L++) {
      const nodes = level.map((l, i) => (l >= L ? i : -1)).filter(i => i >= 0);
      const A = new Map(nodes.map(i => [i, new Set()]));
      const m = o.m[Math.min(L, o.m.length - 1)];
      nodes.forEach(i => {
        nodes.filter(j => j !== i).map(j => [dist2(pts[i], pts[j]), j]).sort((a, b) => a[0] - b[0]).slice(0, m)
          .forEach(([, j]) => { A.get(i).add(j); A.get(j).add(i); });
      });
      layers.push(nodes);
      adj.push(new Map([...A].map(([k, v]) => [k, [...v].sort((a, b) => a - b)])));
    }
    const entry = level.indexOf(top);
    return { pts, level, layers, adj, entry, top };
  }
  // Greedy descent: on each layer move to the closest neighbor while that gets closer to q, then drop one layer.
  // Returns the events (for the animation), the node found, and the number of distinct distances computed.
  function hnswSearch(g, q) {
    const seen = new Map(), d = i => { if (!seen.has(i)) seen.set(i, Math.sqrt(dist2(g.pts[i], q))); return seen.get(i); };
    let cur = g.entry; d(cur);
    const ev = [{ t: 'start', L: g.top, node: cur, ops: seen.size }];
    for (let L = g.top; L >= 0; L--) {
      for (;;) {
        let best = cur;
        g.adj[L].get(cur).forEach(j => { if (d(j) < d(best)) best = j; });
        if (best === cur) break;
        ev.push({ t: 'hop', L, from: cur, node: best, ops: seen.size });
        cur = best;
      }
      ev.push(L > 0 ? { t: 'down', L, node: cur, ops: seen.size } : { t: 'done', L: 0, node: cur, ops: seen.size });
    }
    const truth = bruteK(g.pts, q, 1)[0];
    return { events: ev, found: cur, truth, ok: cur === truth, ops: seen.size, hops: ev.filter(e => e.t === 'hop').length };
  }
  W.c13clib = { rng, dot, cosine, dist2, unit, score, topK, PHRASES, PHRASE_PTS, TOPICS, ivfData, ivfPoints, kmeans, bruteK, ivfSearch, recallAt, ivfAverage, hnswBuild, hnswSearch };
  if (typeof document === 'undefined') return;

  /* ---------------- DOM helpers ---------------- */
  const G = () => root.GD;
  const tok = n => G().css(n);
  const reduced = () => (G() && G().reducedMotion) ? G().reducedMotion() : false;
  const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  function whenSeen(el, cb) {
    if (!('IntersectionObserver' in root)) { cb(); return { disconnect() {} }; }
    const io = new IntersectionObserver(es => {
      if (es.some(e => e.isIntersecting) && !el.closest('.reveal-target:not(.revealed)')) { io.disconnect(); cb(); }
    }, { threshold: 0.35 });
    io.observe(el);
    return io;
  }
  const PAL = ['--p-blue', '--p-teal', '--p-gold', '--p-green', '--p-purple', '--p-orange', '--p-rose', '--p-slate'];

  if (!document.getElementById('c13c-style')) {
    const st = document.createElement('style'); st.id = 'c13c-style';
    st.textContent = `
.c13c-seg { display: inline-flex; border: 1px solid var(--line); border-radius: 8px; overflow: hidden; }
.c13c-seg button { font: 600 .84em var(--ui); padding: .42em .65em; border: 0; background: var(--surface); color: var(--ink); cursor: pointer; }
.c13c-seg button + button { border-left: 1px solid var(--line); }
.c13c-seg button.on { background: var(--p-blue); color: var(--surface); }
.c13c-list { list-style: none; margin: 0; padding: 0; display: grid; gap: .2em; font: 500 .82em/1.3 var(--ui); }
.c13c-list li { display: flex; justify-content: space-between; gap: .6em; padding: .22em .5em; border-radius: 6px; background: var(--sunk); min-height: 1.35em; }
.c13c-list li b { font-weight: 700; color: var(--pc, var(--ink)); }
.c13c-list li span { font: 600 .95em var(--mono); color: var(--ink-2); }
.c13c-list li.off { visibility: hidden; }
.c13c-stack { display: grid; }
.c13c-stack > * { grid-area: 1 / 1; visibility: hidden; }
.c13c-stack > .on { visibility: visible; }
.c13c-msg { font: 400 .84em/1.45 var(--ui); background: var(--sunk); border-radius: 8px; padding: .5em .7em; }
.c13c-msg b { color: var(--ink); }
.c13c-canvas { touch-action: none; cursor: crosshair; }
.c13c-hb { display: grid; grid-template-columns: minmax(0, 1.7fr) minmax(0, 1fr); gap: 1em; padding: .9em; }
.c13c-hb > * { min-width: 0; }
.c13c-hb svg { width: 100%; height: auto; max-height: 19em; display: block; }
.c13c-hb .ed { stroke: var(--ink-2); stroke-width: .8; opacity: .4; fill: none; }
.c13c-hb .vt { stroke: var(--ink-2); stroke-width: .9; stroke-dasharray: 3 3; opacity: .5; fill: none; }
.c13c-hb .nd { fill: var(--surface); stroke: var(--ink-2); stroke-width: 1.2; }
.c13c-hb .nd.ent { stroke: var(--p-orange); stroke-width: 2.6; }
.c13c-hb .nd.vis { fill: var(--p-orange-soft); stroke: var(--p-orange); stroke-width: 1.6; }
.c13c-hb .nd.cur { fill: var(--p-orange); stroke: var(--p-orange); }
.c13c-hb .nd.hit { fill: var(--p-green); stroke: var(--p-green); }
.c13c-hb .hp { stroke: var(--p-orange); stroke-width: 2.6; fill: none; stroke-linecap: round; }
.c13c-hb .dn { stroke: var(--p-orange); stroke-width: 2; stroke-dasharray: 4 3; fill: none; }
.c13c-hb .pl { fill: var(--p-blue-soft); stroke: var(--p-blue); stroke-width: 1.1; }
.c13c-hb .qs { fill: var(--ink); }
.c13c-hb text { font: 600 12px var(--ui); fill: var(--ink-2); }
.c13c-log { list-style: none; margin: 0; padding: 0; display: grid; gap: .25em; font: 500 .8em/1.35 var(--ui); }
.c13c-log li { padding: .25em .5em; border-radius: 6px; border-left: 4px solid var(--p-slate); background: var(--sunk); opacity: .4; min-height: 2.7em; }
.c13c-log li.done { opacity: 1; border-left-color: var(--p-orange); }
@container (max-width: 680px) { .c13c-hb { grid-template-columns: minmax(0, 1fr); } }`;
    document.head.appendChild(st);
  }

  /* ====================================================================
     c13cmap: dot product, cosine or distance on a toy 2-D map
     ==================================================================== */
  W.c13cmap = function (el) {
    const id = 'c13cmap' + (++uid);
    const MEAS = { dot: 'dot product', cos: 'cosine', euc: 'distance' };
    const MSG = {
      dot: '<b>Dot product</b> rewards length as well as direction: a long vector roughly in the right direction can beat a short one that points the same way. Points beyond the dashed line score higher than the k-th result.',
      cos: '<b>Cosine</b> compares directions only. The dashed rays from the origin enclose every point that scores at least as high as the k-th result, whatever its length.',
      euc: '<b>Distance</b> keeps the points inside the dashed circle around the query. With unequal lengths, short vectors from other topics can be closer than long ones of the same topic.'
    };
    let measure = 'cos', k = 3, normalize = false, q = [0.17, 0.5], dragging = false, map = null;
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Cosine or distance?')}</b><span class="mini">drag the black query point · toy positions</span></div>
      <div class="bench-b">
        <div class="panel"><canvas class="c13c-canvas" aria-label="A 2-D map of sixteen short phrases in four topics, drawn as arrows from the origin, and a query point you can drag. The top results for the chosen measure are ringed."></canvas></div>
        <div class="panel">
          <div><div class="mini">Measure</div><span class="c13c-seg">${Object.entries(MEAS).map(([m, t]) => `<button type="button" data-meas="${m}" class="${m === measure ? 'on' : ''}">${t}</button>`).join('')}</span></div>
          <div class="ctl"><div class="r"><label for="${id}-k">Results k</label><output id="${id}-ko">3</output></div>
            <input type="range" id="${id}-k" min="1" max="5" step="1" value="3"></div>
          <label class="chk"><input type="checkbox" id="${id}-n"> Normalize every vector to length 1</label>
          <ol class="c13c-list">${[0, 1, 2, 3, 4].map(() => '<li class="off"><b>-</b><span>-</span></li>').join('')}</ol>
          <div class="c13c-stack c13c-msg"><div class="on" data-m="agree">&nbsp;</div><div aria-hidden="true"><b>Same top 5 as</b> dot product 5 of 5, distance 5 of 5</div></div>
          <div class="c13c-stack c13c-msg">${Object.keys(MEAS).map(m => `<div data-x="${m}" class="${m === measure ? 'on' : ''}">${MSG[m]}</div>`).join('')}</div>
        </div>
      </div>`;
    const cv = el.querySelector('canvas'), $ = s => el.querySelector(s);
    const view = { x0: -1.85, x1: 1.85, y0: -0.2, y1: 1.8 };
    const shown = () => normalize ? PHRASE_PTS.map(unit) : PHRASE_PTS;
    function panel() {
      const top = topK(q, PHRASE_PTS, k, measure, normalize), qq = normalize ? unit(q) : q, P = shown();
      $('.c13c-list').querySelectorAll('li').forEach((li, i) => {
        if (i >= k) { li.className = 'off'; return; }
        const j = top[i], s = score(qq, P[j], measure);
        li.className = TOPICS[PHRASES[j][1]].c;
        li.innerHTML = `<b>${i + 1}. ${esc(PHRASES[j][0])}</b><span>${measure === 'euc' ? 'dist ' + (-s).toFixed(2) : (measure === 'cos' ? 'cos ' : 'dot ') + s.toFixed(2)}</span>`;
      });
      const others = Object.keys(MEAS).filter(m => m !== measure).map(m => {
        const t = topK(q, PHRASE_PTS, k, m, normalize), same = t.filter(i => top.includes(i)).length;
        return `${MEAS[m]} ${same} of ${k}`;
      });
      $('[data-m=agree]').innerHTML = `<b>Same top ${k} as</b> ${others.join(', ')}`;
      el.querySelectorAll('[data-x]').forEach(d => d.classList.toggle('on', d.dataset.x === measure));
    }
    function draw() {
      if (!cv.offsetParent) return;
      const { ctx, w, h } = G().fit(cv, (view.x1 - view.x0) / (view.y1 - view.y0));
      const sx = w / (view.x1 - view.x0), sy = h / (view.y1 - view.y0);
      const X = x => (x - view.x0) * sx, Y = y => h - (y - view.y0) * sy;
      map = { inv: (px, py) => [view.x0 + px / sx, view.y0 + (h - py) / sy] };
      const ink = tok('--ink'), ink2 = tok('--ink-2'), line = tok('--line'), font = tok('--ui');
      const fs = Math.max(10, Math.round(w / 50));
      ctx.clearRect(0, 0, w, h);
      // axes and unit circle
      ctx.strokeStyle = line; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(0, Y(0)); ctx.lineTo(w, Y(0)); ctx.moveTo(X(0), Y(0)); ctx.lineTo(X(0), 0); ctx.stroke();
      ctx.setLineDash([4, 4]); ctx.beginPath(); ctx.arc(X(0), Y(0), sx, Math.PI, 2 * Math.PI); ctx.stroke(); ctx.setLineDash([]);
      ctx.fillStyle = ink2; ctx.font = `600 ${fs}px ${font}`;
      ctx.fillText('origin', X(0) + 4, Y(0) + fs + 2); ctx.fillText('length 1', X(0.93) + 4, Y(0.12));
      const P = shown(), qd = normalize ? unit(q) : q;
      const top = topK(q, PHRASE_PTS, k, measure, normalize);
      const kth = score(qd, P[top[k - 1]], measure);
      // boundary of the points that score at least as well as the k-th result
      ctx.strokeStyle = tok('--p-orange'); ctx.lineWidth = 2; ctx.setLineDash([6, 4]); ctx.beginPath();
      if (measure === 'euc') { ctx.arc(X(qd[0]), Y(qd[1]), -kth * sx, 0, 2 * Math.PI); }
      else if (measure === 'cos') {
        const a = Math.atan2(qd[1], qd[0]), da = Math.acos(Math.max(-1, Math.min(1, kth))), R = 4;
        ctx.moveTo(X(R * Math.cos(a - da)), Y(R * Math.sin(a - da))); ctx.lineTo(X(0), Y(0)); ctx.lineTo(X(R * Math.cos(a + da)), Y(R * Math.sin(a + da)));
      } else {   // q . x = kth is a line perpendicular to q
        const n2 = dot(qd, qd), p0 = [qd[0] * kth / n2, qd[1] * kth / n2], t = [-qd[1], qd[0]], L = 6 / Math.sqrt(n2);
        ctx.moveTo(X(p0[0] - L * t[0]), Y(p0[1] - L * t[1])); ctx.lineTo(X(p0[0] + L * t[0]), Y(p0[1] + L * t[1]));
      }
      ctx.stroke(); ctx.setLineDash([]);
      // phrases as arrows from the origin
      P.forEach((p, i) => {
        const col = tok('--' + TOPICS[PHRASES[i][1]].c), rank = top.indexOf(i);
        ctx.strokeStyle = col; ctx.globalAlpha = 0.35; ctx.lineWidth = 1.2;
        ctx.beginPath(); ctx.moveTo(X(0), Y(0)); ctx.lineTo(X(p[0]), Y(p[1])); ctx.stroke(); ctx.globalAlpha = 1;
        ctx.fillStyle = col; ctx.beginPath(); ctx.arc(X(p[0]), Y(p[1]), rank >= 0 ? 6 : 4.5, 0, 2 * Math.PI); ctx.fill();
        if (rank >= 0) { ctx.strokeStyle = ink; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(X(p[0]), Y(p[1]), 9.5, 0, 2 * Math.PI); ctx.stroke(); }
        ctx.font = `${rank >= 0 ? 700 : 500} ${fs}px ${font}`; ctx.fillStyle = rank >= 0 ? ink : ink2;
        const lab = (rank >= 0 ? (rank + 1) + '. ' : '') + PHRASES[i][0], tw = ctx.measureText(lab).width;
        ctx.fillText(lab, p[0] >= 0 ? Math.min(w - tw - 2, X(p[0]) + 9) : Math.max(2, X(p[0]) - 9 - tw), Y(p[1]) - 8);
      });
      // query
      ctx.strokeStyle = ink; ctx.lineWidth = 2.2; ctx.beginPath(); ctx.moveTo(X(0), Y(0)); ctx.lineTo(X(qd[0]), Y(qd[1])); ctx.stroke();
      ctx.fillStyle = ink; ctx.beginPath(); ctx.arc(X(qd[0]), Y(qd[1]), 7.5, 0, 2 * Math.PI); ctx.fill();
      ctx.font = `700 ${fs}px ${font}`; ctx.fillText('query', X(qd[0]) + 10, Y(qd[1]) + 16);
      // topic legend
      let lx = 6; ctx.font = `600 ${fs}px ${font}`;
      TOPICS.forEach(t => { ctx.fillStyle = tok('--' + t.c); ctx.fillRect(lx, 6, 10, 10); ctx.fillStyle = ink2; ctx.fillText(t.name, lx + 14, 15); lx += 24 + ctx.measureText(t.name).width; });
    }
    function setQ(e) {
      if (!map) return;
      const r = cv.getBoundingClientRect(), p = map.inv(e.clientX - r.left, e.clientY - r.top);
      p[1] = Math.max(0.03, p[1]);
      const n = norm(p); if (n < 0.15) { p[0] *= 0.15 / n; p[1] *= 0.15 / n; }
      if (n > 1.75) { p[0] *= 1.75 / n; p[1] *= 1.75 / n; }
      q = p; panel(); draw();
    }
    cv.addEventListener('pointerdown', e => { dragging = true; cv.setPointerCapture(e.pointerId); setQ(e); });
    cv.addEventListener('pointermove', e => { if (dragging) setQ(e); });
    cv.addEventListener('pointerup', () => { dragging = false; });
    cv.addEventListener('pointercancel', () => { dragging = false; });
    el.querySelectorAll('button[data-meas]').forEach(b => { b.onclick = () => { measure = b.dataset.meas; el.querySelectorAll('button[data-meas]').forEach(x => x.classList.toggle('on', x === b)); panel(); draw(); }; });
    $('#' + id + '-k').addEventListener('input', e => { k = +e.target.value; $('#' + id + '-ko').textContent = k; panel(); draw(); });
    $('#' + id + '-n').addEventListener('change', e => { normalize = e.target.checked; panel(); draw(); });
    panel(); draw();
    return { redraw: draw, onSlide() { draw(); } };
  };

  /* ====================================================================
     c13civf: an IVF index you can probe
     ==================================================================== */
  W.c13civf = function (el) {
    const id = 'c13civf' + (++uid), N = 900, KNN = 10, A = 1.6;   // the data fill an A x 1 rectangle, drawn with one scale
    const pts = ivfPoints(12, N, A);
    let K = 16, nprobe = 1, q = [0.5 * A, 0.5], km = kmeans(pts, K, 5, 25), avg = null, grid = null, dragging = false, map = null;
    (function pickStart() {   // start on a cell border, so that nprobe = 1 visibly misses some neighbors
      const r = rng(77);
      for (let t = 0; t < 400; t++) {
        const c = [(0.2 + 0.6 * r()) * A, 0.2 + 0.6 * r()], rec = recallAt(ivfSearch(pts, km, c, 1, KNN).found, bruteK(pts, c, KNN));
        if (rec >= 0.3 && rec <= 0.6) { q = c; break; }
      }
    })();
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'IVF index')}</b><span class="mini">${N} points · k = ${KNN} · click or drag to move the query</span></div>
      <div class="bench-b">
        <div class="panel"><canvas class="c13c-canvas" aria-label="Points in colored cells found by k-means. The query is a black star; the cells that are searched are tinted, the others white with faded points. The true ten nearest neighbors are ringed."></canvas></div>
        <div class="panel">
          <div class="ctl"><div class="r"><label for="${id}-K">Cells (nlist)</label><output id="${id}-Ko">16</output></div>
            <input type="range" id="${id}-K" min="4" max="48" step="4" value="16"></div>
          <div class="ctl"><div class="r"><label for="${id}-p">Cells searched (nprobe)</label><output id="${id}-po">1</output></div>
            <input type="range" id="${id}-p" min="1" max="8" step="1" value="1"></div>
          <div class="metrics"><div><b data-m="rec">-</b><span>recall@10, this query</span></div><div><b data-m="ops">-</b><span>distances computed</span></div><div><b data-m="avg">-</b><span>mean recall@10, 300 queries</span></div></div>
          <div class="c13c-stack c13c-msg"><div class="on" data-m="msg">&nbsp;</div><div aria-hidden="true"><b>48 + 888 = 936</b> distances: 48 to the centroids, then 888 to the points in the 8 nearest cells. Missed here: 10 of 10. Over 300 queries: 888 distances on average, 100% of brute force.</div></div>
        </div>
      </div>`;
    const cv = el.querySelector('canvas'), $ = s => el.querySelector(s);
    function stats() {
      const res = ivfSearch(pts, km, q, nprobe, KNN), truth = bruteK(pts, q, KNN), rec = recallAt(res.found, truth);
      if (!avg) avg = ivfAverage(pts, km, nprobe, KNN, 300, 99);
      $('[data-m=rec]').textContent = rec.toFixed(1);
      $('[data-m=ops]').textContent = `${res.ops} of ${N}`;
      $('[data-m=avg]').textContent = avg.recall.toFixed(2);
      $('[data-m=msg]').innerHTML = `<b>${K} + ${res.scanned} = ${res.ops}</b> distances: ${K} to the centroids, then ${res.scanned} to the points in the ${nprobe === 1 ? 'nearest cell' : nprobe + ' nearest cells'}. Missed here: ${KNN - Math.round(rec * KNN)} of ${KNN}. Over 300 queries: ${Math.round(avg.ops)} distances on average, ${(100 * avg.ops / N).toFixed(0)}% of brute force.`;
      return { res, truth };
    }
    function draw() {
      if (!cv.offsetParent) return;
      const { ctx, w, h } = G().fit(cv, A);
      const S = h, X = x => x * S, Y = y => h - y * S;
      map = { inv: (px, py) => [px / S, 1 - py / S] };
      const { res, truth } = stats();
      const probed = new Set(res.probed);
      const cs = 3, gw = Math.ceil(w / cs), gh = Math.ceil(h / cs);   // cell map on a coarse grid, cached per size and K
      if (!grid || grid.w !== gw || grid.h !== gh || grid.K !== K) {
        const lab = new Int16Array(gw * gh);
        for (let j = 0; j < gh; j++) for (let i = 0; i < gw; i++) {
          const p = [(i + 0.5) * cs / S, 1 - (j + 0.5) * cs / S]; let b = 0, bd = Infinity;
          km.cent.forEach((c, t) => { const d = dist2(c, p); if (d < bd) { bd = d; b = t; } });
          lab[j * gw + i] = b;
        }
        grid = { w: gw, h: gh, K, lab };
      }
      ctx.clearRect(0, 0, w, h);
      const cols = PAL.map(t => tok(t)), soft = PAL.map(t => tok(t + '-soft')), surf = tok('--surface'), ink = tok('--ink'), ink2 = tok('--ink-2'), line = tok('--line');
      for (let j = 0; j < gh; j++) for (let i = 0; i < gw; i++) {
        const c = grid.lab[j * gw + i];
        ctx.fillStyle = probed.has(c) ? soft[c % 8] : surf;
        ctx.fillRect(i * cs, j * cs, cs, cs);
      }
      ctx.fillStyle = ink2; ctx.globalAlpha = 0.5;   // cell borders
      for (let j = 0; j < gh; j++) for (let i = 0; i < gw; i++) {
        const c = grid.lab[j * gw + i];
        if ((i < gw - 1 && grid.lab[j * gw + i + 1] !== c) || (j < gh - 1 && grid.lab[(j + 1) * gw + i] !== c)) ctx.fillRect(i * cs + cs - 1, j * cs + cs - 1, 1.4, 1.4);
      }
      ctx.globalAlpha = 1;
      const fset = new Set(res.found);
      pts.forEach((p, i) => {
        const c = km.assign[i];
        ctx.globalAlpha = probed.has(c) ? 1 : 0.28;
        ctx.fillStyle = cols[c % 8]; ctx.beginPath(); ctx.arc(X(p[0]), Y(p[1]), 2.3, 0, 2 * Math.PI); ctx.fill();
      });
      ctx.globalAlpha = 1;
      truth.forEach(i => {
        const p = pts[i];
        ctx.strokeStyle = fset.has(i) ? tok('--good') : tok('--warn'); ctx.lineWidth = 2;
        ctx.beginPath(); ctx.arc(X(p[0]), Y(p[1]), 5.5, 0, 2 * Math.PI); ctx.stroke();
      });
      km.cent.forEach((c, t) => {
        ctx.strokeStyle = probed.has(t) ? ink : line; ctx.lineWidth = 2;
        ctx.beginPath(); ctx.moveTo(X(c[0]) - 4, Y(c[1]) - 4); ctx.lineTo(X(c[0]) + 4, Y(c[1]) + 4); ctx.moveTo(X(c[0]) + 4, Y(c[1]) - 4); ctx.lineTo(X(c[0]) - 4, Y(c[1]) + 4); ctx.stroke();
      });
      ctx.fillStyle = ink; ctx.beginPath();   // query star
      for (let s = 0; s < 10; s++) { const a = -Math.PI / 2 + s * Math.PI / 5, r = s % 2 ? 3.6 : 8.5; ctx[s ? 'lineTo' : 'moveTo'](X(q[0]) + r * Math.cos(a), Y(q[1]) + r * Math.sin(a)); }
      ctx.closePath(); ctx.fill();
      ctx.font = `600 ${Math.max(10, Math.round(w / 52))}px ${tok('--ui')}`; ctx.fillStyle = ink;
      const leg = 'rings: true 10 nearest (green found, red missed) · ×: centroid';
      ctx.globalAlpha = 0.85; ctx.fillStyle = surf; ctx.fillRect(2, h - 4 - Math.max(10, Math.round(w / 52)) - 4, ctx.measureText(leg).width + 8, Math.max(10, Math.round(w / 52)) + 7); ctx.globalAlpha = 1;
      ctx.fillStyle = ink; ctx.fillText(leg, 6, h - 6);
    }
    function setQ(e) {
      if (!map) return;
      const r = cv.getBoundingClientRect(), p = map.inv(e.clientX - r.left, e.clientY - r.top);
      q = [Math.min(A, Math.max(0, p[0])), Math.min(1, Math.max(0, p[1]))]; draw();
    }
    cv.addEventListener('pointerdown', e => { dragging = true; cv.setPointerCapture(e.pointerId); setQ(e); });
    cv.addEventListener('pointermove', e => { if (dragging) setQ(e); });
    cv.addEventListener('pointerup', () => { dragging = false; });
    cv.addEventListener('pointercancel', () => { dragging = false; });
    $('#' + id + '-K').addEventListener('input', e => {
      K = +e.target.value; $('#' + id + '-Ko').textContent = K;
      km = kmeans(pts, K, 5, 25); avg = null; grid = null; draw();
    });
    $('#' + id + '-p').addEventListener('input', e => { nprobe = +e.target.value; $('#' + id + '-po').textContent = nprobe; avg = null; draw(); });
    draw();
    return { redraw: draw, onSlide() { draw(); } };
  };

  /* ====================================================================
     c13chnsw: greedy search down the layers (animation)
     ==================================================================== */
  W.c13chnsw = function (el) {
    const N = 70, g = hnswBuild(31, N);
    const qr = rng(404);
    const newQ = () => [0.08 + 0.84 * qr(), 0.1 + 0.8 * qr()];
    let q = [0.84, 0.2], run = hnswSearch(g, q), cur = -1, timer = 0, seen = null;
    // layer L is drawn as a parallelogram; a point (u, v) in [0, 1]^2 maps to the screen with a skew
    const PW = 400, PD = 78, SK = 80, LX = 76, TOP = [240, 126, 12];
    const P = (L, p) => [LX + SK * (1 - p[1]) + PW * p[0], TOP[L] + PD * (1 - p[1])];
    const Ls = [...Array(g.top + 1).keys()];
    const planes = Ls.map(L => {
      const a = P(L, [0, 1]), b = P(L, [1, 1]), c = P(L, [1, 0]), d = P(L, [0, 0]);
      return `<path class="pl" d="M${a} L${b} L${c} L${d} Z"/><text x="2" y="${TOP[L] + PD / 2 + 2}">layer ${L}</text><text x="2" y="${TOP[L] + PD / 2 + 17}" style="font-weight:500">${g.layers[L].length} points</text>`;
    }).join('');
    const f = v => v.toFixed(1);
    const vert = [], edges = [], nodes = [];
    for (let L = g.top; L >= 0; L--) {
      g.adj[L].forEach((nb, i) => nb.forEach(j => { if (j > i) { const a = P(L, g.pts[i]), b = P(L, g.pts[j]); edges.push(`<line class="ed" x1="${f(a[0])}" y1="${f(a[1])}" x2="${f(b[0])}" y2="${f(b[1])}"/>`); } }));
      g.layers[L].forEach(i => {
        const a = P(L, g.pts[i]);
        nodes.push(`<circle class="nd" data-n="${L}-${i}" cx="${f(a[0])}" cy="${f(a[1])}" r="${L ? 4.6 : 3.6}"/>`);
        if (L > 0) { const b = P(L - 1, g.pts[i]); vert.push(`<line class="vt" x1="${f(a[0])}" y1="${f(a[1])}" x2="${f(b[0])}" y2="${f(b[1])}"/>`); }
      });
    }
    const MSG = {
      idle: 'Press Replay to watch a search, or Step through it.',
      start: 'Start at the entry point on the top layer, where the few links are long.',
      hop: 'Move to the neighbor closest to the query: one hop.',
      down: 'No neighbor on this layer is closer. Drop to the same point one layer down.',
      ok: 'No neighbor on the bottom layer is closer: stop. Greedy search found the nearest point.',
      miss: 'Stuck: no neighbor is closer, yet this is not the nearest point. Real HNSW keeps a list of candidates (efSearch) to avoid this.'
    };
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'HNSW search')}</b><span class="mini">${N} points · greedy search from the top layer down</span></div>
      <div class="c13c-hb">
        <div><svg viewBox="0 0 560 326" role="img" aria-label="Three stacked layers of a graph. The top layer has a few points, the bottom layer all of them. A search path starts at the entry point on the top layer, hops toward the query, drops a layer and continues until it stops on the bottom layer.">
          ${planes}<g>${edges.join('')}</g><g>${vert.join('')}</g><g data-g="path"></g><g>${nodes.join('')}</g><g data-g="q"></g>
        </svg></div>
        <div class="panel">
          <ol class="c13c-log">${Array.from({ length: g.top + 2 }, () => '<li>&nbsp;</li>').join('')}</ol>
          <div class="metrics"><div><b data-m="hops">-</b><span>hops</span></div><div><b data-m="ops">-</b><span>distances computed</span></div><div><b>${N}</b><span>brute force</span></div></div>
          <div class="c13c-stack c13c-msg">${Object.entries(MSG).map(([k, t]) => `<div data-x="${k}">${t}</div>`).join('')}</div>
          <div class="btns"><button type="button" class="btn" data-a="step">Step</button><button type="button" class="btn primary" data-a="play">Replay</button><button type="button" class="btn" data-a="new">New query</button></div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s);
    function drawQ() {
      const star = (x, y) => { let d = ''; for (let s = 0; s < 10; s++) { const a = -Math.PI / 2 + s * Math.PI / 5, r = s % 2 ? 3 : 7; d += (s ? 'L' : 'M') + f(x + r * Math.cos(a)) + ',' + f(y + r * Math.sin(a)); } return d + 'Z'; };
      const t = P(g.top, q);
      $('[data-g=q]').innerHTML = Ls.map(L => { const a = P(L, q); return `<path class="qs" d="${star(a[0], a[1])}"/>`; }).join('') +
        `<text x="${f(t[0] + 9)}" y="${f(t[1] - 6)}" style="fill:var(--ink);font-weight:700">query</text>`;
    }
    function layerText(L, evs) {
      const e = evs.filter(x => x.L === L);
      if (!e.length) return '';
      const hops = e.filter(x => x.t === 'hop').length, last = e[e.length - 1];
      const end = last.t === 'down' ? ', then down' : last.t === 'done' ? ', stop' : '';
      return `<b>Layer ${L}:</b> ${hops} hop${hops === 1 ? '' : 's'}${end}`;
    }
    function show(i) {
      cur = Math.max(-1, Math.min(run.events.length - 1, i));
      const evs = run.events.slice(0, cur + 1), last = evs[evs.length - 1];
      $('[data-g=path]').innerHTML = evs.map(e => {
        if (e.t === 'hop') { const a = P(e.L, g.pts[e.from]), b = P(e.L, g.pts[e.node]); return `<line class="hp" x1="${f(a[0])}" y1="${f(a[1])}" x2="${f(b[0])}" y2="${f(b[1])}"/>`; }
        if (e.t === 'down') { const a = P(e.L, g.pts[e.node]), b = P(e.L - 1, g.pts[e.node]); return `<line class="dn" x1="${f(a[0])}" y1="${f(a[1])}" x2="${f(b[0])}" y2="${f(b[1])}"/>`; }
        return '';
      }).join('');
      el.querySelectorAll('.nd').forEach(c => c.setAttribute('class', 'nd'));
      const mark = (L, n, cls) => { const c = el.querySelector(`[data-n="${L}-${n}"]`); if (c) c.classList.add(cls); };
      mark(g.top, g.entry, 'ent');
      evs.forEach(e => { mark(e.L, e.node, 'vis'); if (e.t === 'down') mark(e.L - 1, e.node, 'vis'); });
      if (last) { if (last.t === 'done') mark(0, last.node, run.ok ? 'hit' : 'cur'); else mark(last.t === 'down' ? last.L - 1 : last.L, last.node, 'cur'); }
      el.querySelectorAll('.c13c-log li').forEach((li, k) => {
        const L = g.top - k;
        if (L >= 0) { const t = layerText(L, evs); li.innerHTML = t || `Layer ${L}`; li.classList.toggle('done', !!t); }
        else {
          const fin = !!last && last.t === 'done';
          li.innerHTML = fin ? (run.ok ? '<b>Result:</b> the true nearest neighbor' : '<b>Result:</b> a near point, not the nearest') : 'Result';
          li.classList.toggle('done', fin);
        }
      });
      $('[data-m=hops]').textContent = last ? evs.filter(e => e.t === 'hop').length : '-';
      $('[data-m=ops]').textContent = last ? last.ops : '-';
      const key = !last ? 'idle' : last.t === 'done' ? (run.ok ? 'ok' : 'miss') : last.t;
      el.querySelectorAll('[data-x]').forEach(d => d.classList.toggle('on', d.dataset.x === key));
      $('[data-a=step]').disabled = cur >= run.events.length - 1;
    }
    function stop() { clearInterval(timer); timer = 0; $('[data-a=play]').textContent = 'Replay'; }
    function play() {
      if (timer) { stop(); return; }
      if (reduced()) { show(run.events.length - 1); return; }
      show(-1); $('[data-a=play]').textContent = 'Pause';
      timer = setInterval(() => { if (!el.offsetParent) { stop(); return; } if (cur >= run.events.length - 1) stop(); else show(cur + 1); }, 900);
    }
    $('[data-a=play]').onclick = play;
    $('[data-a=step]').onclick = () => { stop(); show(cur + 1); };
    $('[data-a=new]').onclick = () => { stop(); q = newQ(); run = hnswSearch(g, q); drawQ(); show(-1); play(); };
    drawQ(); show(run.events.length - 1);
    seen = whenSeen(el, () => { if (!reduced()) play(); });
    return { redraw() {}, onSlide() {}, destroy() { stop(); seen && seen.disconnect(); } };
  };
})();
