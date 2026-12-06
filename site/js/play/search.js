/* Search and planning lab (#play-search): path search on a grid you can draw (walls, mud, water, draggable start and
   goal) with breadth-first, depth-first, uniform-cost, greedy best-first, A* (five heuristics, weighted) and
   bidirectional search, one at a time or racing side by side; and game-tree search with minimax and alpha-beta.
   The Inspector explains any cell (g, h, f, parent, why it was expanded when it was) or any game-tree node
   (its value, α and β at this step, and why a branch was pruned) from the same objects the canvas draws
   (search-algo.js). */
(function () {
  'use strict';
  const M = window.PGM, A = window.PGA.search, T = PG.tex, F = PG.fmt;
  const SIZES = { s: [21, 13], m: [31, 19], l: [41, 25] };
  const SHORT = { bfs: 'Breadth-first', dfs: 'Depth-first', ucs: 'Uniform cost', greedy: 'Greedy best-first', astar: 'A*', wastar: 'Weighted A*', bibfs: 'Bidirectional BFS' };
  const RACE = ['bfs', 'dfs', 'ucs', 'greedy', 'astar', 'wastar', 'bibfs'];
  const TREES = { rn: [3, 2, 'Textbook 3 × 2 (Russell & Norvig)'], b2d3: [2, 3, 'Binary, depth 3'], b2d4: [2, 4, 'Binary, depth 4'], b3d3: [3, 3, 'Three-way, depth 3'] };
  const RN = [3, 12, 8, 2, 4, 6, 14, 5, 2];
  const HN = { manhattan: 'Manhattan', euclid: 'Euclidean', chebyshev: 'Chebyshev', octile: 'octile', zero: 'zero' };
  const inf = v => (v === Infinity ? '+∞' : v === -Infinity ? '−∞' : F(v, 0));
  const tinf = v => (v === Infinity ? '+\\infty' : v === -Infinity ? '-\\infty' : String(v));

  PG.register('search', function (body, api) {
    const P = api.params;
    const st = {
      mode: P.mode === 'game' ? 'game' : 'path', gen: A.GENS[P.gen] ? P.gen : 'field', size: SIZES[P.size] ? P.size : 'm', seed: +P.seed || 3,
      diag: P.diag === '1', terr: P.terr != null ? P.terr === '1' : true, algo: A.ALGOS[P.algo] ? P.algo : 'astar', h: A.HEUR[P.h] ? P.h : 'manhattan', w: P.w != null ? M.clamp(+P.w, 1, 5) : 1, ww: P.ww != null ? M.clamp(+P.ww, 1, 5) : 2,
      race: P.race === '1', racers: P.rc ? P.rc.split(',').filter(k => RACE.includes(k)).slice(0, 4) : ['bfs', 'ucs', 'greedy', 'astar'],
      nums: P.nums !== '0', tool: 'inspect',
      tree: TREES[P.tr] ? P.tr : 'rn', gm: P.gm === 'mm' ? 'mm' : 'ab', ord: ['given', 'best', 'worst'].includes(P.ord) ? P.ord : 'given', leaves: null, tseed: 1
    };
    if (!st.racers.length) st.racers = ['bfs', 'astar'];
    let g = null, edited = false, runs = [], opt = NaN, h2go = null, finishedBefore = false;
    let T0 = null, AB = null, kEv = 0;

    /* ---------- layout ---------- */
    const L = PG.layout(body);
    if (!document.getElementById('search-style')) {
      const s = document.createElement('style'); s.id = 'search-style';
      s.textContent = '.pg-stage.se-race2{grid-template-columns:minmax(0,1fr) minmax(0,1fr)}.pg-stage.se-race3,.pg-stage.se-race4{grid-template-columns:minmax(0,1fr) minmax(0,1fr);grid-template-rows:minmax(0,1fr) minmax(0,1fr)}'
        + '.se-alg,.se-h,.se-run,.se-run2{display:flex;flex-direction:column;gap:.55em}.se-alg:empty,.se-h:empty{display:none}.se-chips{display:grid;grid-template-columns:1fr 1fr;gap:.2em .6em}.se-star{color:var(--p-purple);font-weight:700}.se-yes{color:var(--good);font-weight:700}.se-no{color:var(--warn);font-weight:700}.se-why{border-left:3px solid var(--p-purple);padding:.1em 0 .1em .6em;margin:.4em 0}'
        + '@media (max-width:760px){.pg-stage.se-race2,.pg-stage.se-race3,.pg-stage.se-race4{grid-template-columns:minmax(0,1fr);grid-template-rows:none}.pg-stage.se-race2 .pg-cv,.pg-stage.se-race3 .pg-cv,.pg-stage.se-race4 .pg-cv{min-height:62vw}}';
      document.head.appendChild(s);
    }
    const gMode = PG.ui.group(L.rail, '');
    PG.ui.seg(gMode, { label: 'Lab', value: st.mode, options: [['path', 'Path search on a grid'], ['game', 'Game tree: minimax and alpha-beta']], onChange: v => { st.mode = v; modeUI(); insp.pin(null); } });

    // path mode
    const gMaze = PG.ui.group(L.rail, 'Maze');
    PG.ui.select(gMaze, { label: 'Generator', value: st.gen, options: Object.entries(A.GENS), onChange: v => { st.gen = v; newGrid(); } });
    PG.ui.seg(gMaze, { label: 'Size', value: st.size, options: [['s', 'Small'], ['m', 'Medium'], ['l', 'Large']], onChange: v => { st.size = v; newGrid(); } });
    PG.ui.check(gMaze, { label: 'Sprinkle mud (cost 5) and water (cost 10)', value: st.terr, onChange: v => { st.terr = v; newGrid(); } });
    PG.ui.buttons(gMaze, [{ label: 'New maze', onClick: () => { st.seed++; newGrid(); } }, { label: 'Clear search', onClick: () => { finishedBefore = false; resetRuns(); } }]);
    PG.ui.seg(gMaze, { label: 'Moves', value: st.diag ? '8' : '4', options: [['4', '4 directions'], ['8', '8 (diagonal costs ×√2)']], onChange: v => { st.diag = v === '8'; g.diag = st.diag; algUI(); afterEdit(true); } });
    PG.ui.seg(gMaze, { label: 'Clicking the grid', value: 'inspect', options: [['inspect', 'Inspect', 'Hover or click to explain; drag the start or goal'], ['wall', 'Wall', 'Paint or erase walls'], ['mud', 'Mud', 'Paint mud (cost 5)'], ['water', 'Water', 'Paint water (cost 10)'], ['erase', 'Erase', 'Back to open ground (cost 1)'], ['start', 'Start'], ['goal', 'Goal']], onChange: v => { st.tool = v; } });
    PG.ui.legend(gMaze, [['var(--p-green)', 'start'], ['var(--p-rose)', 'goal'], ['color-mix(in srgb, var(--p-gold) 45%, var(--surface))', 'mud ×5', 1], ['color-mix(in srgb, var(--p-blue) 45%, var(--surface))', 'water ×10', 1], ['var(--p-teal)', 'explored', 1], ['var(--p-gold)', 'frontier'], ['var(--p-orange)', 'path', 'l']]);

    const gAlg = PG.ui.group(L.rail, 'Algorithm');
    const chkRace = PG.ui.check(gAlg, { label: 'Race mode: up to four side by side', value: st.race, onChange: v => { st.race = v; insp.pin(null); algUI(); buildStage(); resetRuns(); } });
    const algBox = PG.el(gAlg, 'div', 'se-alg'), raceBox = PG.el(gAlg, 'div', 'se-chips');
    const hBox = PG.el(gAlg, 'div', 'se-h');
    const runBox = PG.el(gAlg, 'div', 'se-run');
    PG.ui.check(gAlg, { label: 'Expansion order numbers', value: st.nums, onChange: v => { st.nums = v; save(); draw(); } });

    // game mode
    const gTree = PG.ui.group(L.rail, 'Game tree');
    const selTree = PG.ui.select(gTree, { label: 'Tree', value: st.tree, options: Object.entries(TREES).map(([k, v]) => [k, v[2]]), onChange: v => { st.tree = v; st.leaves = null; newTree(); } });
    PG.ui.buttons(gTree, [{ label: 'Random leaves', onClick: () => { st.tseed++; st.leaves = randomLeaves(); newTree(true); } }, { label: 'Textbook values', title: 'Russell & Norvig 3 × 2 tree', onClick: () => { st.tree = 'rn'; selTree.set('rn', true); st.leaves = RN.slice(); newTree(true); } }]);
    PG.ui.seg(gTree, { label: 'Search', value: st.gm, options: [['mm', 'Minimax'], ['ab', 'Alpha-beta pruning']], onChange: v => { st.gm = v; newTree(true); } });
    PG.ui.seg(gTree, { label: 'Move ordering', value: st.ord, options: [['given', 'As drawn'], ['best', 'Best first', 'Search the best child first (ideal ordering, using the true values)'], ['worst', 'Worst first']], onChange: v => { st.ord = v; newTree(true); } });
    const sLeaf = PG.ui.slider(gTree, { label: 'Value of the selected leaf', min: -20, max: 20, step: 1, value: 0, onInput: v => { const s = insp.pinned; if (s && s.kind === 'node' && T0.nodes[s.id] && !T0.nodes[s.id].kids.length) { st.leaves[T0.nodes[s.id].leaf] = v; newTree(false, true); } } });
    const leafNote = PG.ui.note(gTree, 'Click a leaf (square) to pin it, then set its value here.');
    const runBox2 = PG.el(gTree, 'div', 'se-run2');

    const met = PG.ui.metrics(L.rail, ['', '', '']);
    const metNote = PG.ui.note(L.rail, '');

    function algUI() {
      algBox.innerHTML = ''; raceBox.innerHTML = ''; hBox.innerHTML = '';
      if (!st.race) PG.ui.select(algBox, { label: 'Search', value: st.algo, options: Object.entries(A.ALGOS), onChange: v => { st.algo = v; insp.pin(null); algUI(); resetRuns(); } });
      else {
        PG.ui.note(raceBox, 'Pick two to four:');
        PG.el(raceBox, 'span', '', '');
        RACE.forEach(k => {
          const c = PG.ui.check(raceBox, { label: SHORT[k], value: st.racers.includes(k), onChange: v => {
            if (v && st.racers.length >= 4) { c.set(false, true); metNote.textContent = 'Four at most: untick one first.'; return; }
            if (!v && st.racers.length <= 2) { c.set(true, true); metNote.textContent = 'A race needs at least two.'; return; }
            st.racers = v ? RACE.filter(x => st.racers.includes(x) || x === k) : st.racers.filter(x => x !== k);
            insp.pin(null); buildStage(); resetRuns();
          } });
        });
      }
      const usesH = st.race ? st.racers.some(k => k === 'greedy' || k === 'astar' || k === 'wastar') : (st.algo === 'greedy' || st.algo === 'astar');
      if (usesH) {
        PG.ui.select(hBox, { label: 'Heuristic h', value: st.h, options: Object.entries(A.HEUR).map(([k, v]) => [k, v.name]), onChange: v => { st.h = v; insp.pin(null); algUI(); afterEdit(true); } });
        const adm = A.admissible(st.h, st.diag);
        PG.ui.note(hBox, adm ? 'Admissible with these moves: it never overestimates the remaining cost.' : 'Not admissible with diagonal moves: one diagonal step costs √2 but Manhattan counts 2. A* may return a longer path.');
      }
      if (st.race ? st.racers.includes('wastar') : st.algo === 'astar') PG.ui.slider(hBox, { label: st.race ? 'Weight w (weighted A*)' : 'Weight w (1 = plain A*)', min: 1, max: 5, step: 0.1, value: st.race ? st.ww : st.w, fmt: v => v.toFixed(1), onChange: v => { if (st.race) st.ww = v; else st.w = v; afterEdit(true); } });
    }
    function modeUI() {
      const path = st.mode === 'path';
      gMaze.hidden = gAlg.hidden = !path; gTree.hidden = path;
      makeRunner(); buildStage();
      if (path) { if (!g) newGrid(); else resetRuns(); } else newTree(true);
      save();
    }

    /* ---------- runner ---------- */
    let runner = null;
    function makeRunner() {
      if (runner) runner.stop();
      runBox.innerHTML = ''; runBox2.innerHTML = '';
      const vis = () => cvs.length && cvs[0].c.visible();
      runner = st.mode === 'path'
        ? PG.runner(runBox, { step: pathStep, reset: () => { finishedBefore = false; resetRuns(); }, draw: frame, toEnd: () => { runs.forEach(r => { let i = 0; while (r.S.step() && i++ < 1e6); }); }, visible: vis, speeds: [['Slow', 0.12], ['Normal', 0.5], ['Fast', 4], ['Max', 60]], speed: 1, stepLabel: 'Expand one' })
        : PG.runner(runBox2, { step: () => { if (kEv >= AB.events.length) return false; kEv++; return kEv < AB.events.length; }, reset: () => { kEv = 0; }, draw: frame, toEnd: () => { kEv = AB.events.length; }, visible: vis, speeds: [['Slow', 0.04], ['Normal', 0.12], ['Fast', 0.6]], speed: 1, stepLabel: 'Next event' });
    }

    /* ---------- path search state ---------- */
    function specOf(k) { if (k === 'wastar') return { algo: 'astar', h: st.h, w: st.ww }; if (k === 'astar') return { algo: 'astar', h: st.h, w: st.race ? 1 : st.w }; return { algo: k, h: st.h, w: 1 }; }
    function newGrid() {
      const [W, H] = SIZES[st.size];
      g = A.generate(st.gen, W, H, st.seed); g.diag = st.diag;
      if (st.terr && st.gen !== 'field') A.terrain(g, st.seed, Math.round(W * H / 80));
      edited = false; finishedBefore = false; insp.pin(null); algUI(); resetRuns();
    }
    function resetRuns() {
      if (runner) runner.stop();
      g.diag = st.diag;
      const keys = st.race ? st.racers : [st.algo];
      runs = keys.map(k => ({ key: k, spec: specOf(k), S: A.create(g, specOf(k).algo, specOf(k)) }));
      const ref = A.run(g, 'ucs', {}); opt = ref.found ? ref.cost : NaN;
      h2go = A.costToGo(g);
      if (finishedBefore) runs.forEach(r => { let i = 0; while (r.S.step() && i++ < 1e6); });
      save(); frame(true);
    }
    function afterEdit(keep) { if (keep !== true) edited = true; finishedBefore = runs.length && runs.every(r => r.S.done); resetRuns(); }
    function pathStep() { let more = false; runs.forEach(r => { if (!r.S.done) more = r.S.step() || more; }); return more || runs.some(r => !r.S.done); }

    /* ---------- game tree state ---------- */
    function randomLeaves() { const [b, d] = TREES[st.tree], r = M.rng(st.tseed * 101 + 7); return Array.from({ length: Math.pow(b, d) }, () => Math.round(r() * 20)); }
    function newTree(toStart, keepStep) {
      const [b, d] = TREES[st.tree];
      if (!st.leaves || st.leaves.length !== Math.pow(b, d)) st.leaves = st.tree === 'rn' ? RN.slice() : randomLeaves();
      T0 = A.tree(b, d, st.leaves);
      AB = A.alphabeta(T0, { prune: st.gm === 'ab', order: st.ord });
      if (keepStep) kEv = Math.min(kEv, AB.events.length); else kEv = toStart ? 0 : AB.events.length;
      if (!keepStep) { const s = insp.pinned; if (s && s.kind === 'node' && !T0.nodes[s.id]) insp.pin(null); }
      save(); frame(true);
    }

    /* ---------- stage ---------- */
    let cvs = [];
    function buildStage() {
      L.stage.innerHTML = ''; cvs = [];
      L.stage.className = 'pg-stage';
      if (st.mode === 'game') { const c = PG.canvas(L.stage, { label: 'The game tree: MAX and MIN nodes, leaf values, α and β' }); cvs.push({ c, slot: 0 }); attachTree(cvs[0]); return; }
      const n = st.race ? st.racers.length : 1;
      if (n > 1) L.stage.classList.add('se-race' + n);
      for (let i = 0; i < n; i++) { const c = PG.canvas(L.stage, { label: 'The grid: walls, terrain, explored cells, the frontier and the path', drag: true }); cvs.push({ c, slot: i }); attachGrid(cvs[i]); }
    }

    /* ---------- drawing: grid ---------- */
    function geo(f) { const top = cvs.length > 1 ? 34 : 4, pad = 4, cs = Math.max(3, Math.min((f.w - 2 * pad) / g.W, (f.h - top - pad) / g.H)); return { cs, ox: (f.w - cs * g.W) / 2, oy: top + (f.h - top - pad - cs * g.H) / 2, top }; }
    const cxy = (G, s) => [G.ox + (s % g.W + 0.5) * G.cs, G.oy + (Math.floor(s / g.W) + 0.5) * G.cs];
    function hit(G, p) { const x = Math.floor((p.x - G.ox) / G.cs), y = Math.floor((p.y - G.oy) / G.cs); return x < 0 || y < 0 || x >= g.W || y >= g.H ? -1 : y * g.W + x; }
    function drawGrid(o) {
      if (!o.c.visible()) return;
      const f = o.c.fit(), ctx = f.ctx, C = PG.col(), G = geo(f), cs = G.cs, r = runs[o.slot]; o.G = G;
      ctx.fillStyle = C.surface; ctx.fillRect(0, 0, f.w, f.h);
      if (!r) return;
      const S = r.S, front = S.inFrontier ? S.inFrontier() : new Set(), ne = Math.max(1, S.expanded);
      const sel = insp.active(), selS = sel && sel.kind === 'cell' ? sel.s : -1;
      for (let s = 0; s < g.W * g.H; s++) {
        const x0 = G.ox + (s % g.W) * cs, y0 = G.oy + Math.floor(s / g.W) * cs, c = g.cost[s];
        let fill = c === 0 ? (C.dark ? PG.mix(C.slate, C.surface, 0.3) : PG.mix(C.slate, C.ink, 0.3)) : c === 5 ? PG.mix(C.surface, C.gold, 0.42) : c === 10 ? PG.mix(C.surface, C.blue, 0.42) : C.surface;
        ctx.fillStyle = fill; ctx.fillRect(x0, y0, cs + 0.5, cs + 0.5);
        if (c > 0 && S.order[s] >= 0) {
          const t = S.order[s] / ne, base = S.algo === 'bibfs' && S.sideOf && S.sideOf[s] === 1 ? C.purple : C.teal;
          ctx.fillStyle = PG.rgba(PG.mix(base, S.algo === 'bibfs' ? base : C.purple, t * 0.8), 0.32 + 0.25 * (1 - t)); ctx.fillRect(x0, y0, cs + 0.5, cs + 0.5);
          if (st.nums && cs >= 17) PG.text(ctx, String(S.order[s] + 1), x0 + cs / 2, y0 + cs / 2, { C, size: Math.min(11, cs * 0.38), align: 'center', color: C.ink, mono: true });
        } else if (c > 0 && front.has(s)) {
          ctx.strokeStyle = C.gold; ctx.lineWidth = Math.max(1.5, cs * 0.12); ctx.strokeRect(x0 + cs * 0.12, y0 + cs * 0.12, cs * 0.76, cs * 0.76);
        }
        if (c === 10 && cs >= 10) { ctx.strokeStyle = PG.rgba(C.blue, 0.55); ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x0 + cs * 0.2, y0 + cs * 0.8); ctx.quadraticCurveTo(x0 + cs * 0.35, y0 + cs * 0.68, x0 + cs * 0.5, y0 + cs * 0.8); ctx.quadraticCurveTo(x0 + cs * 0.65, y0 + cs * 0.92, x0 + cs * 0.8, y0 + cs * 0.8); ctx.stroke(); }
        if (c === 5 && cs >= 10) { ctx.fillStyle = PG.rgba(C.gold, 0.8); ctx.beginPath(); ctx.arc(x0 + cs * 0.28, y0 + cs * 0.78, cs * 0.06, 0, 7); ctx.arc(x0 + cs * 0.72, y0 + cs * 0.82, cs * 0.06, 0, 7); ctx.fill(); }
      }
      if (cs >= 9) { ctx.strokeStyle = PG.rgba(C.line, 0.7); ctx.lineWidth = 0.6; ctx.beginPath(); for (let x = 0; x <= g.W; x++) { ctx.moveTo(G.ox + x * cs, G.oy); ctx.lineTo(G.ox + x * cs, G.oy + g.H * cs); } for (let y = 0; y <= g.H; y++) { ctx.moveTo(G.ox, G.oy + y * cs); ctx.lineTo(G.ox + g.W * cs, G.oy + y * cs); } ctx.stroke(); }
      // why the selected cell: its parent chain, and the frontier ranking at the moment it was expanded
      if (selS >= 0 && g.cost[selS] > 0) {
        const chain = []; for (let s = selS, i = 0; s >= 0 && i < g.W * g.H; s = S.parent[s], i++) chain.push(s);
        if (chain.length > 1) { ctx.beginPath(); chain.forEach((s, i) => { const [x, y] = cxy(G, s); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }); ctx.strokeStyle = PG.rgba(C.purple, 0.85); ctx.lineWidth = Math.max(1.5, cs * 0.12); ctx.setLineDash([cs * 0.3, cs * 0.2]); ctx.stroke(); ctx.setLineDash([]); }
        const inf0 = S.info[selS];
        if (inf0) inf0.frontier.forEach((e, i) => { const [x, y] = cxy(G, e.s); ctx.beginPath(); ctx.arc(x, y, Math.max(6, cs * 0.36), 0, 7); ctx.fillStyle = i === 0 ? C.purple : PG.rgba(C.gold, 0.9); ctx.fill(); PG.text(ctx, String(i + 1), x, y + 0.5, { C, size: Math.max(9, cs * 0.4), align: 'center', bold: true, color: C.surface }); });
      }
      if (S.path.length > 1) {
        ctx.beginPath(); S.path.forEach((s, i) => { const [x, y] = cxy(G, s); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
        ctx.strokeStyle = PG.rgba(C.surface, 0.9); ctx.lineWidth = Math.max(3, cs * 0.34); ctx.stroke(); ctx.strokeStyle = C.orange; ctx.lineWidth = Math.max(2, cs * 0.2); ctx.stroke();
      }
      for (const [s, col, t] of [[g.start, C.green, 'S'], [g.goal, C.rose, 'G']]) { if (s < 0) continue; const [x, y] = cxy(G, s); ctx.beginPath(); ctx.arc(x, y, Math.max(5, cs * 0.42), 0, 7); ctx.fillStyle = col; ctx.fill(); ctx.strokeStyle = C.surface; ctx.lineWidth = 1.5; ctx.stroke(); if (cs >= 11) PG.text(ctx, t, x, y + 0.5, { C, size: Math.max(8, cs * 0.45), align: 'center', bold: true, color: C.surface }); }
      if (selS >= 0) { const x0 = G.ox + (selS % g.W) * cs, y0 = G.oy + Math.floor(selS / g.W) * cs; ctx.strokeStyle = C.ink; ctx.lineWidth = 2.2; ctx.strokeRect(x0 + 1, y0 + 1, cs - 2, cs - 2); }
      if (cvs.length > 1) {
        const ok = S.found && isFinite(opt) ? Math.abs(S.cost - opt) < 1e-9 : null;
        PG.text(ctx, name(r), 8, 10, { C, bold: true, size: 12.5, color: C.ink });
        PG.text(ctx, `${S.expanded} expanded · ${S.found ? 'cost ' + F(S.cost, 1) + (ok ? ' · optimal' : ' · not optimal') : S.done ? 'no path' : 'searching…'}`, 8, 25, { C, size: 11.5, color: ok === false ? C.warn : ok ? C.good : C.ink2 });
      }
      if (S.err) PG.text(ctx, S.err, f.w / 2, f.h / 2, { C, align: 'center', size: 13, halo: true, color: C.ink2 });
    }
    const name = r => (r.key === 'wastar' ? `Weighted A* (w = ${F(r.spec.w, 1)})` : r.key === 'astar' && r.spec.w > 1 ? `Weighted A* (w = ${F(r.spec.w, 1)})` : A.ALGOS[r.spec.algo].replace(' (Dijkstra)', '')) + (r.spec.algo === 'greedy' || r.spec.algo === 'astar' ? ` · ${HN[st.h]}` : '');

    /* ---------- drawing: game tree ---------- */
    let treeGeo = null;
    function treeLayout(f) {
      const nL = T0.leaves.length, d = T0.d, mx = 48, top = 40, bot = 40, sp = (f.w - 2 * mx) / nL, pos = new Array(T0.nodes.length);
      T0.leaves.forEach((id, i) => (pos[id] = [mx + (i + 0.5) * sp, top + (f.h - top - bot)]));
      for (let i = T0.nodes.length - 1; i >= 0; i--) { const nd = T0.nodes[i]; if (nd.kids.length) { const xs = nd.kids.map(k => pos[k][0]); pos[i] = [(Math.min(...xs) + Math.max(...xs)) / 2, top + (f.h - top - bot) * nd.depth / d]; } }
      return { pos, r: M.clamp(sp * 0.36, 8, 17) };
    }
    function nodeName(id) {
      const nd = T0.nodes[id]; if (nd.parent < 0) return 'root';
      const chain = []; for (let i = id; T0.nodes[i].parent >= 0; i = T0.nodes[i].parent) { const p = T0.nodes[T0.nodes[i].parent]; chain.push(p.kids.indexOf(i)); }
      chain.reverse();
      return chain.map((k, j) => (j % 2 === 0 ? String.fromCharCode(65 + k) : String(k + 1))).join('');
    }
    function drawTree(o) {
      if (!o.c.visible() || !T0) return;
      const f = o.c.fit(), ctx = f.ctx, C = PG.col(), Lt = treeLayout(f), { pos, r } = Lt; treeGeo = Lt;
      ctx.fillStyle = C.surface; ctx.fillRect(0, 0, f.w, f.h);
      const { st: ns, cur } = A.replay(T0, AB.events, kEv), sel = insp.active(), selId = sel && sel.kind === 'node' ? sel.id : -1;
      // levels
      for (let dpt = 0; dpt <= T0.d; dpt++) { const y = T0.nodes.find(nd => nd.depth === dpt); if (!y) continue; PG.text(ctx, dpt === T0.d ? 'leaves' : dpt % 2 === 0 ? 'MAX' : 'MIN', 6, pos[y.id][1], { C, size: 10.5, bold: true, color: dpt === T0.d ? C.ink2 : dpt % 2 === 0 ? C.blue : C.orange }); }
      // edges
      T0.nodes.forEach(nd => nd.kids.forEach((k, j) => {
        const a = pos[nd.id], b = pos[k], pr = ns[k].pruned;
        ctx.beginPath(); ctx.moveTo(a[0], a[1] + r * 0.6); ctx.lineTo(b[0], b[1] - r * 0.7);
        ctx.strokeStyle = pr ? PG.rgba(C.ink2, 0.25) : ns[k].visited ? C.ink2 : PG.rgba(C.ink2, 0.45); ctx.lineWidth = ns[k].visited && !pr ? 2 : 1.2; ctx.setLineDash(pr ? [3, 3] : []); ctx.stroke(); ctx.setLineDash([]);
        if (pr && !ns[nd.id].pruned) { const mxp = a[0] + (b[0] - a[0]) * 0.45, myp = a[1] + (b[1] - a[1]) * 0.45; ctx.strokeStyle = C.warn; ctx.lineWidth = 2.2; ctx.beginPath(); ctx.moveTo(mxp - 6, myp + 2); ctx.lineTo(mxp + 2, myp - 6); ctx.moveTo(mxp - 2, myp + 6); ctx.lineTo(mxp + 6, myp - 2); ctx.stroke(); }
        if (st.ord !== 'given') { const order = A.childOrder(T0, nd, st.ord).indexOf(k); PG.text(ctx, String(order + 1), a[0] + (b[0] - a[0]) * 0.3 + 6, a[1] + (b[1] - a[1]) * 0.3, { C, size: 10, color: C.purple, bold: true, halo: true }); }
      }));
      // nodes
      T0.nodes.forEach(nd => {
        const [x, y] = pos[nd.id], s = ns[nd.id], leaf = !nd.kids.length, col = leaf ? C.slate : nd.max ? C.blue : C.orange;
        const a = s.pruned ? 0.1 : leaf ? (s.done ? 0.42 : 0.14) : s.done ? 0.62 : s.visited ? 0.36 : 0.14;
        ctx.beginPath();
        if (leaf) ctx.rect(x - r * 0.95, y - r * 0.8, r * 1.9, r * 1.6);
        else if (nd.max) { ctx.moveTo(x, y - r * 1.05); ctx.lineTo(x + r * 1.1, y + r * 0.8); ctx.lineTo(x - r * 1.1, y + r * 0.8); ctx.closePath(); }
        else { ctx.moveTo(x, y + r * 1.05); ctx.lineTo(x + r * 1.1, y - r * 0.8); ctx.lineTo(x - r * 1.1, y - r * 0.8); ctx.closePath(); }
        ctx.fillStyle = PG.mix(C.surface, col, a); ctx.fill(); ctx.strokeStyle = s.pruned ? PG.rgba(C.ink2, 0.35) : col; ctx.lineWidth = leaf && s.done ? 2.2 : 1.4; ctx.stroke();
        const txt = leaf ? String(nd.value) : s.visited ? inf(s.v) : '';
        if (txt) PG.text(ctx, txt, x, y + (leaf ? 0.5 : nd.max ? r * 0.18 : -r * 0.18), { C, size: Math.max(9, Math.min(13, r * 0.8)), align: 'center', bold: true, color: s.pruned ? PG.rgba(C.ink2, 0.6) : C.ink });
        if (!leaf && s.visited && st.gm === 'ab') PG.text(ctx, `α ${inf(s.alpha)} β ${inf(s.beta)}`, x + r * 1.2, y - r * 0.9, { C, size: 10, align: 'left', color: s.pruned ? PG.rgba(C.ink2, 0.5) : C.ink2, mono: true, halo: true });
        if (nd.id === cur && kEv > 0 && kEv < AB.events.length) { ctx.beginPath(); ctx.arc(x, y, r * 1.45, 0, 7); ctx.strokeStyle = C.gold; ctx.lineWidth = 3; ctx.stroke(); }
        if (nd.id === selId) { ctx.beginPath(); ctx.arc(x, y, r * 1.7, 0, 7); ctx.strokeStyle = C.purple; ctx.lineWidth = 2.2; ctx.setLineDash([4, 3]); ctx.stroke(); ctx.setLineDash([]); }
      });
      const e = AB.events[kEv - 1];
      PG.text(ctx, kEv === 0 ? 'Press Next event or Play to start at the root.' : `Event ${kEv} of ${AB.events.length}: ${describe(e, true)}`, 10, 14, { C, size: 12, bold: true, color: C.ink });
      if (st.gm === 'ab') PG.text(ctx, 'α: what MAX can already guarantee · β: what MIN can guarantee · cut once α ≥ β', 10, f.h - 12, { C, size: 10.5, color: C.ink2 });
    }
    function describe(e, plain) {
      if (!e) return '';
      const nd = T0.nodes[e.node], nm = nodeName(e.node), role = nd.kids.length ? (nd.max ? 'MAX' : 'MIN') : 'leaf';
      if (e.type === 'enter') return nd.kids.length ? `enter ${role} ${nm}` + (st.gm === 'ab' ? ` with α = ${inf(e.alpha)}, β = ${inf(e.beta)}` : '') : `visit leaf ${nm}`;
      if (e.type === 'leaf') return `leaf ${nm} has value ${e.value}`;
      if (e.type === 'update') return `${role} ${nm}: child ${nodeName(e.child)} returned ${e.cv}, so v = ${nd.max ? 'max' : 'min'}(${inf(e.prev)}, ${e.cv}) = ${inf(e.v)}` + (st.gm === 'ab' ? (nd.max ? `, α = ${inf(e.alpha)}` : `, β = ${inf(e.beta)}`) : '');
      if (e.type === 'prune') return `${role} ${nm}: v = ${inf(e.v)} ${nd.max ? '≥ β' : '≤ α'} = ${inf(nd.max ? e.beta : e.alpha)}, so skip ${e.pruned.map(nodeName).join(', ')}`;
      if (e.type === 'exit') return `${role} ${nm} returns ${inf(e.value)}${e.cut ? ' (a bound: it was cut short)' : ''}`;
      return '';
    }

    function draw() { if (st.mode === 'game') cvs.forEach(drawTree); else cvs.forEach(drawGrid); }
    let lastRefresh = 0;
    function frame(force) {
      draw(); metrics();
      const now = performance.now();
      if (force === true || !runner || !runner.playing() || now - lastRefresh > 300) { lastRefresh = now; insp.refresh(); }
    }
    function metLabels(ls) { met.el.querySelectorAll('.pg-mt span').forEach((sp, i) => (sp.textContent = ls[i])); }
    function metrics() {
      if (st.mode === 'game') {
        metLabels(['Leaves evaluated', 'Leaves skipped', 'Root value']);
        const { st: ns } = A.replay(T0, AB.events, kEv), ev = T0.leaves.filter(id => ns[id].done).length, pr = T0.leaves.filter(id => ns[id].pruned).length;
        met.set(`${ev} / ${T0.leaves.length}`, String(pr), ns[0].done ? String(ns[0].v) : '–');
        metNote.textContent = `Minimax value of the root: ${A.minimaxValue(T0, 0)}. ${st.gm === 'ab' ? `Alpha-beta evaluates ${AB.visitedLeaves.length} of ${T0.leaves.length} leaves with this ordering` + (st.ord === 'best' ? ' (the best case, about b^(d/2) instead of b^d).' : '.') : 'Minimax evaluates every leaf.'}`;
        if (runner) runner.info(`${kEv}/${AB.events.length}`);
        return;
      }
      metLabels(['Expanded', 'Path cost', 'Optimal?']);
      const r = runs[0]; if (!r) return;
      const S = r.S, ok = S.found && isFinite(opt) ? Math.abs(S.cost - opt) < 1e-9 : null;
      met.set(String(S.expanded), S.found ? F(S.cost, 2) : S.done ? 'none' : '…', ok == null ? (S.done && !S.found ? 'no path' : '…') : ok ? 'yes' : 'no');
      let note = isFinite(opt) ? `The cheapest path costs ${F(opt, 2)} (uniform-cost search). ` : 'There is no path from the start to the goal. ';
      if (runs.length > 1) note += runs.map(q => `${SHORT[q.key]}: ${q.S.expanded} expanded${q.S.found ? ', cost ' + F(q.S.cost, 1) : ''}`).join(' · ');
      else note += `Frontier: ${S.live ? S.live().length : 0} cells. ${S.algo === 'bfs' || S.algo === 'bibfs' ? 'This search ignores terrain costs: it finds the fewest moves.' : S.algo === 'dfs' ? 'Depth-first search gives no guarantee about the path.' : ''}`;
      metNote.textContent = note;
      if (runner) runner.info(runs.every(q => q.S.done) ? 'done' : '');
    }

    /* ---------- pointer ---------- */
    function attachGrid(o) {
      const el = o.c.el; let drag = null;
      const paint = s => {
        const t = st.tool, val = { wall: 0, mud: 5, water: 10, erase: 1 }[t];
        if (s === g.start || s === g.goal) return false;
        if (drag.mode == null) drag.mode = g.cost[s] === val && t !== 'erase' ? 'erase' : 'paint';
        const want = drag.mode === 'erase' ? 1 : val;
        if (g.cost[s] === want) return false; g.cost[s] = want; return true;
      };
      PG.pointer(el, {
        down: p => {
          if (!o.G) return false; const s = hit(o.G, p); if (s < 0) return false;
          if (st.tool === 'inspect') { if (s === g.start || s === g.goal) { drag = { end: s === g.start ? 'start' : 'goal', moved: false }; return true; } return false; }
          runner.stop();
          if (st.tool === 'start' || st.tool === 'goal') { if (g.cost[s] > 0 && s !== (st.tool === 'start' ? g.goal : g.start)) { g[st.tool] = s; afterEdit(); } return true; }
          drag = { mode: null, changed: false }; drag.changed = paint(s); if (drag.changed) draw(); return true;
        },
        drag: p => {
          if (!drag || !o.G) return; const s = hit(o.G, p); if (s < 0) return;
          if (drag.end) { if (g.cost[s] > 0 && s !== g.start && s !== g.goal) { g[drag.end] = s; drag.moved = true; finishedBefore = true; resetRuns(); } return; }
          if (paint(s)) { drag.changed = true; draw(); }
        },
        up: () => { if (drag && !drag.end && drag.changed) afterEdit(); if (drag && drag.end && drag.moved) edited = true, save(); drag = null; },
        click: p => { if (st.tool !== 'inspect' || !o.G) return; const s = hit(o.G, p); insp.toggle(s >= 0 ? { kind: 'cell', id: o.slot + ':' + s, s, slot: o.slot } : null); draw(); },
        hover: p => { if (st.tool !== 'inspect' || !o.G) return; const s = hit(o.G, p); el.style.cursor = s === g.start || s === g.goal ? 'grab' : 'default'; insp.hover(s >= 0 ? { kind: 'cell', id: o.slot + ':' + s, s, slot: o.slot } : null); if (!insp.pinned) drawSoon(); },
        leave: () => { insp.hover(null); drawSoon(); }
      });
      el.addEventListener('keydown', e => {
        const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key], cur = insp.pinned && insp.pinned.kind === 'cell' ? insp.pinned.s : g.start;
        if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); insp.pin({ kind: 'cell', id: o.slot + ':' + g.goal, s: g.goal, slot: o.slot }); draw(); }
        else if (d) { e.preventDefault(); const x = M.clamp(cur % g.W + d[0], 0, g.W - 1), y = M.clamp(Math.floor(cur / g.W) + d[1], 0, g.H - 1), s = y * g.W + x; insp.pin({ kind: 'cell', id: o.slot + ':' + s, s, slot: o.slot }); draw(); }
      });
    }
    function attachTree(o) {
      const el = o.c.el;
      const at = p => { if (!treeGeo) return null; let b = -1, bd = treeGeo.r * 1.6; treeGeo.pos.forEach((q, i) => { const d = Math.hypot(q[0] - p.x, q[1] - p.y); if (d < bd) { bd = d; b = i; } }); return b >= 0 ? { kind: 'node', id: b } : null; };
      PG.pointer(el, {
        click: p => { const s = at(p); insp.toggle(s); syncLeaf(); draw(); },
        hover: p => { insp.hover(at(p)); el.style.cursor = at(p) ? 'pointer' : 'default'; if (!insp.pinned) drawSoon(); },
        leave: () => { insp.hover(null); drawSoon(); }
      });
      el.addEventListener('keydown', e => {
        const s = insp.pinned && insp.pinned.kind === 'node' ? T0.nodes[insp.pinned.id] : null;
        if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') { e.preventDefault(); runner.stop(); kEv = M.clamp(kEv + (e.key === 'ArrowRight' ? 1 : -1), 0, AB.events.length); frame(true); }
        else if ((e.key === 'ArrowUp' || e.key === 'ArrowDown') && s && !s.kids.length) { e.preventDefault(); sLeaf.set(M.clamp(s.value + (e.key === 'ArrowUp' ? 1 : -1), -20, 20)); }
      });
    }
    function syncLeaf() {
      const s = insp.pinned, nd = s && s.kind === 'node' ? T0.nodes[s.id] : null, isLeaf = nd && !nd.kids.length;
      sLeaf.input.disabled = !isLeaf; if (isLeaf) sLeaf.set(nd.value, true);
      leafNote.textContent = isLeaf ? `Editing leaf ${nodeName(nd.id)}. Up and down arrow keys on the tree also change it.` : 'Click a leaf (square) to pin it, then set its value here.';
    }
    let dsoon = 0;
    const drawSoon = () => { cancelAnimationFrame(dsoon); dsoon = requestAnimationFrame(draw); };

    /* ---------- Inspector ---------- */
    const IDLE = {
      bfs: ['<p>Breadth-first search (BFS) takes the oldest cell in the frontier (a first-in, first-out queue). It explores in rings of equal move count, so it finds a path with the fewest moves, but it ignores what the moves cost: mud and water look like open ground.</p>', 'expand the oldest entry: queue (FIFO)'],
      dfs: ['<p>Depth-first search (DFS) takes the newest cell (a last-in, first-out stack) and keeps going until it hits a dead end, then backs up. It uses little memory, but its path can wander far from the shortest one.</p>', 'expand the newest entry: stack (LIFO)'],
      ucs: ['<p>Uniform-cost search (Dijkstra\'s algorithm) always expands the cell with the lowest path cost g so far. It grows in contours of equal cost, so mud and water bend its frontier. It finds the cheapest path, but it searches in every direction.</p>', 'f(n)=g(n)'],
      greedy: ['<p>Greedy best-first search expands the cell that looks closest to the goal, by the heuristic h alone. It is often very fast, but it ignores the cost already paid, so it can run into traps and return expensive paths.</p>', 'f(n)=h(n)'],
      astar: ['<p>A* expands the cell with the lowest f = g + h: the cost so far plus an estimate of the cost to go. If h never overestimates (admissible), A* returns a cheapest path, and a better h means fewer expansions. Weighted A* uses f = g + w·h with w &gt; 1: faster, and its path costs at most w times the optimum.</p>', 'f(n)=g(n)+w\\,h(n)'],
      bibfs: ['<p>Bidirectional breadth-first search grows one breadth-first search from the start and another from the goal (purple), one layer at a time, and stops when they meet. Two searches of half the depth explore far fewer cells than one of full depth. Like BFS it counts moves, not costs.</p>', '\\text{meet when the two frontiers touch}']
    };
    const pathIdle = () => {
      if (st.race) return { kicker: 'Race', title: `${runs.length} searches on the same maze`, body: '<p>Each panel runs one search on the same grid, one expansion per step for all of them. The header shows how many cells each expanded, the cost of its path, and whether that path is optimal (as cheap as uniform-cost search finds).</p><p>Click a cell in any panel: the Inspector explains it for that search, and lists when each other search expanded it.</p>', rows: runs.map(r => [name(r), `${r.S.expanded} expanded${r.S.found ? `, cost ${F(r.S.cost, 2)}` : ''}`]) };
      const c = IDLE[st.algo], r = runs[0];
      const rows = [['moves', st.diag ? '8 directions (diagonal ×√2, no corner cutting)' : '4 directions'], ['cell costs', 'open 1, mud 5, water 10 (paid on entering)']];
      if (st.algo === 'greedy' || st.algo === 'astar') rows.push(['heuristic', A.HEUR[st.h].name], ['admissible here?', A.admissible(st.h, st.diag) ? 'yes' : 'no']);
      if (st.algo === 'astar') rows.push(['weight w', F(st.w, 1) + (st.w > 1 ? (A.admissible(st.h, st.diag) ? ` (path ≤ ${F(st.w, 1)} × optimal)` : ' (no bound: h is not admissible)') : ' (plain A*)')]);
      if (r) rows.push(['expanded so far', String(r.S.expanded)]);
      return { kicker: A.ALGOS[st.algo], title: 'How it picks the next cell', body: c[0], tex: c[1], rows, foot: 'Click any cell to see its g, h and f, its parent, and why it was expanded when it was (the purple chain is its path back to the start; the numbered dots were the frontier\'s best entries at that moment). Drag the start or the goal.' };
    };
    function cellCard(sel, C) {
      const r = runs[sel.slot]; if (!r) return null;
      const S = r.S, s = sel.s, x = s % g.W + 1, y = Math.floor(s / g.W) + 1, c = g.cost[s];
      const nm = name(r), kick = `${runs.length > 1 ? nm + ' · ' : ''}Cell (${x}, ${y}) · ${c === 0 ? 'wall' : A.TERRAIN[c]}`;
      if (c === 0) return { kicker: kick, title: 'A wall', body: '<p>No search can enter it.</p>' };
      const al = S.algo, usesH = al === 'greedy' || al === 'astar', hv = A.hval(g, S.hk, s), w = S.w, hs = h2go ? h2go[s] : NaN;
      const rows = [];
      const gval = S.G[s];
      if (al === 'bibfs') rows.push(['moves from the start', S.d[0][s] >= 0 ? String(S.d[0][s]) : '–'], ['moves from the goal', S.d[1][s] >= 0 ? String(S.d[1][s]) : '–']);
      else rows.push(['g: cost of the best path found to here', isFinite(gval) ? F(gval, 2) : '∞ (not reached)']);
      if (usesH) rows.push(['h: heuristic estimate to the goal', F(hv, 2)], ['true cheapest cost to the goal h*', isFinite(hs) ? F(hs, 2) : 'unreachable']);
      if (usesH && isFinite(hs)) rows.push(['h ≤ h* here?', hv <= hs + 1e-9 ? '<span class="se-yes">yes</span>' : '<span class="se-no">no: h overestimates</span>']);
      if (al === 'astar' && isFinite(gval)) rows.push([`f = g + ${w > 1 ? F(w, 1) + '·' : ''}h`, F(gval + w * hv, 2)]);
      if (S.parent[s] >= 0) rows.push(['parent (came from)', `(${S.parent[s] % g.W + 1}, ${Math.floor(S.parent[s] / g.W) + 1})`]);
      if (runs.length > 1) runs.forEach((q, i) => { if (i !== sel.slot) rows.push([`${SHORT[q.key]} expanded it`, q.S.order[s] >= 0 ? `#${q.S.order[s] + 1}` : 'no']); });
      const inf0 = S.info[s];
      let title, body = '', tex = null;
      const keyName = al === 'ucs' ? 'g' : al === 'greedy' ? 'h' : al === 'astar' ? 'f' : null;
      if (inf0) {
        title = `Expanded #${inf0.order + 1}${s === g.goal ? ': the goal, so the search stops' : s === g.start ? ': the start' : ''}`;
        const why = al === 'bfs' ? 'It was the oldest cell in the queue (first in, first out).' : al === 'dfs' ? 'It was the newest cell on the stack (last in, first out).' : al === 'bibfs' ? `It was next in the current layer of the search from the ${inf0.side ? 'goal' : 'start'} (${inf0.depth} moves away).` : `It had the lowest ${keyName} in the frontier${inf0.frontier.length > 1 && Math.abs(S.pri(inf0.frontier[1].g, inf0.frontier[1].s) - inf0.pri) < 1e-9 ? ' (a tie, broken by the smaller h, then by the older entry)' : ''}.`;
        body = `<div class="se-why"><b>Why now?</b> ${why} The frontier held ${inf0.size} cells; its best entries at that moment (numbered dots on the grid):</div>`;
        const fr = inf0.frontier.map((e, i) => {
          const pr = al === 'bfs' || al === 'dfs' || al === 'bibfs' ? '' : al === 'astar' ? `f = ${F(e.g, 2)} + ${w > 1 ? F(w, 1) + '·' : ''}${F(S.H(e.s), 2)} = ${F(S.pri(e.g, e.s), 2)}` : al === 'ucs' ? `g = ${F(e.g, 2)}` : `h = ${F(S.H(e.s), 2)}`;
          return [`${i === 0 ? '<span class="se-star">1 ★</span>' : i + 1}. (${e.s % g.W + 1}, ${Math.floor(e.s / g.W) + 1})`, pr || (al === 'bibfs' ? `${e.g} moves` : `g = ${F(e.g, 2)}`)];
        });
        rows.unshift(...[['frontier at that moment', al === 'astar' ? 'f = g + h' : keyName ? keyName : 'order']].concat(fr), ['—', '']);
        if (al === 'astar') tex = `f(n)=g(n)+${w > 1 ? T.n(w, 1) + '\\,' : ''}h(n)=${T.n(inf0.g, 2)}+${w > 1 ? T.n(w, 1) + '\\cdot' : ''}${T.n(inf0.h, 2)}=${T.n(inf0.pri, 2)}`;
        else if (al === 'ucs') tex = `f(n)=g(n)=${T.n(inf0.g, 2)}`;
        else if (al === 'greedy') tex = `f(n)=h(n)=${T.n(inf0.h, 2)}`;
      } else if (S.seen[s] && !S.done) {
        title = 'In the frontier, waiting';
        body = `<p>The search has reached this cell but not expanded it yet. ${keyName ? `It waits until its ${keyName} is the lowest in the frontier.` : al === 'bfs' ? 'It waits for its turn in the queue.' : al === 'dfs' ? 'It waits on the stack: newer cells go first.' : 'It waits for its layer.'}</p>`;
      } else if (S.seen[s]) { title = 'Reached but never expanded'; body = '<p>The search found the goal before it needed this cell.</p>'; }
      else { title = 'Not reached'; body = `<p>${S.done ? 'The search finished without touching this cell.' : 'The search has not reached it yet.'}</p>`; }
      if (usesH) body += `<p>${A.admissible(S.hk, g.diag) ? `The ${HN[S.hk]} heuristic never overestimates with these moves (admissible), so ${al === 'astar' && w === 1 ? 'A* returns an optimal path.' : al === 'astar' ? `weighted A* returns a path within ${F(w, 1)} × the optimum.` : 'it is a fair estimate, though greedy search still ignores g.'}` : 'Manhattan distance can overestimate when diagonal moves are allowed (one diagonal step costs √2, Manhattan counts 2), so A* is not guaranteed optimal here.'} h counts every remaining step as open ground (cost 1), so terrain makes h* larger than h.</p>`;
      if (s === g.goal && S.found) body += `<p>The path costs ${F(S.cost, 2)}${isFinite(opt) ? `; the cheapest possible is ${F(opt, 2)}, so it is ${Math.abs(S.cost - opt) < 1e-9 ? '<span class="se-yes">optimal</span>' : '<span class="se-no">not optimal</span>'}` : ''}.</p>`;
      return { kicker: kick, title, color: inf0 ? C.purple : C.gold, body, tex, rows };
    }
    function nodeCard(id, C) {
      const nd = T0.nodes[id]; if (!nd) return null;
      const { st: ns } = A.replay(T0, AB.events, kEv), s = ns[id], leaf = !nd.kids.length, nm = nodeName(id), role = leaf ? 'Leaf' : nd.max ? 'MAX node' : 'MIN node';
      const truth = A.minimaxValue(T0, id), hist = AB.events.slice(0, kEv).filter(e => e.node === id).map(e => describe(e));
      let title, body;
      if (s.pruned) {
        const e = AB.events[s.prunedBy], p = T0.nodes[e.node];
        title = 'Pruned: never searched';
        body = `<div class="se-why"><b>Why?</b> At ${p.max ? 'MAX' : 'MIN'} node ${nodeName(e.node)}, the value so far was v = ${inf(e.v)}, and ${p.max ? `v ≥ β = ${inf(e.beta)}: MIN higher up already has a choice worth ${inf(e.beta)} or less, so it will never let play reach here` : `v ≤ α = ${inf(e.alpha)}: MAX higher up already has a choice worth ${inf(e.alpha)} or more, so it will never come here`}. Whatever ${e.pruned.length > 1 ? 'the skipped branches' : 'the skipped branch'} hold cannot change the decision at the root.</div>`;
      } else if (!s.visited) { title = 'Not searched yet'; body = '<p>The search has not reached this node at this step.</p>'; }
      else if (leaf) { title = `Leaf value ${nd.value}`; body = '<p>A position at the end of the search: its value comes from the game (or an evaluation function), not from search.</p>'; }
      else { title = s.done ? `Returns ${inf(s.v)}` : `So far v = ${inf(s.v)}`; body = `<p>${nd.max ? 'MAX picks the largest child value.' : 'MIN picks the smallest child value.'} ${st.gm === 'ab' ? (nd.max ? 'Each child raises α to the best value found so far; once v ≥ β, the rest are cut.' : 'Each child lowers β to the best (lowest) value found so far; once v ≤ α, the rest are cut.') : ''}</p>` + (s.cut ? `<p>This node stopped early, so ${inf(s.v)} is only ${nd.max ? 'a lower' : 'an upper'} bound on its true value (the true minimax value is ${truth}). A bound is enough: the node above will not choose it either way.</p>` : ''); }
      const rows = [['role', role + (nd.depth ? ` (depth ${nd.depth})` : ' (root)')], [leaf ? 'leaf value' : 'value now', s.visited || leaf ? inf(leaf ? nd.value : s.v) : '–']];
      if (st.gm === 'ab' && !leaf && s.visited) rows.push(['α (MAX\'s guarantee)', inf(s.alpha)], ['β (MIN\'s guarantee)', inf(s.beta)]);
      if (st.gm === 'ab' && leaf && s.visited) rows.push(['α, β when visited', `${inf(s.alpha)}, ${inf(s.beta)}`]);
      rows.push(['true minimax value', String(truth)]);
      const tex = leaf ? null : st.gm === 'ab' ? (nd.max ? `v\\leftarrow\\max(v,\\,\\text{child}),\\quad \\alpha\\leftarrow\\max(\\alpha,v),\\quad \\text{cut if } v\\ge\\beta${s.visited ? `\\quad(v=${tinf(s.v)},\\ \\alpha=${tinf(s.alpha)},\\ \\beta=${tinf(s.beta)})` : ''}` : `v\\leftarrow\\min(v,\\,\\text{child}),\\quad \\beta\\leftarrow\\min(\\beta,v),\\quad \\text{cut if } v\\le\\alpha${s.visited ? `\\quad(v=${tinf(s.v)},\\ \\alpha=${tinf(s.alpha)},\\ \\beta=${tinf(s.beta)})` : ''}`) : (nd.max ? `V(n)=\\max_{c}V(c)=${truth}` : `V(n)=\\min_{c}V(c)=${truth}`);
      return { kicker: `${role} ${nm}`, title, color: s.pruned ? C.slate : leaf ? C.slate : nd.max ? C.blue : C.orange, body, tex, steps: hist.length ? hist : null, rows, foot: leaf ? 'Pin a leaf and change its value with the slider in the rail.' : '' };
    }
    const insp = PG.inspector(L.insp, {
      idle: () => {
        if (st.mode === 'path' || !T0) return g ? pathIdle() : { title: 'Loading' };
        const ab = st.gm === 'ab';
        return { kicker: ab ? 'Alpha-beta pruning' : 'Minimax', title: ab ? 'Same answer, fewer leaves' : 'Assume both players play perfectly', body: ab ? '<p>Alpha-beta search returns exactly the minimax value but skips branches that cannot change the decision. α is the value MAX can already guarantee somewhere on the path from the root, β the value MIN can guarantee. When a node\'s value crosses that window (α ≥ β), its remaining children are pruned (greyed, red cut mark). Good move ordering prunes more: with the best child first it evaluates about b^(d/2) leaves instead of b^d.</p>' : '<p>Minimax searches the whole tree. MAX (triangles pointing up) picks the child with the largest value, MIN (pointing down) the smallest, from the leaves up to the root. It evaluates every leaf.</p>', tex: ab ? ['\\text{MAX: } v=\\max(v,\\text{child}),\\ \\alpha=\\max(\\alpha,v),\\ \\text{stop if } v\\ge\\beta', '\\text{MIN: } v=\\min(v,\\text{child}),\\ \\beta=\\min(\\beta,v),\\ \\text{stop if } v\\le\\alpha'] : 'V(n)=\\begin{cases}\\text{value}(n)&n\\text{ a leaf}\\\\ \\max_c V(c)& n\\text{ MAX}\\\\ \\min_c V(c)& n\\text{ MIN}\\end{cases}', rows: [['leaves', String(T0.leaves.length)], ['evaluated by this search', String(AB.visitedLeaves.length)], ['root value', String(AB.value)]], foot: 'Step with Next event (or the left and right arrow keys on the tree). Click any node to see its value, α and β at this step, and why a branch was pruned.' };
      },
      explain: sel => {
        const C = PG.col();
        if (sel.kind === 'node') return st.mode === 'game' ? nodeCard(sel.id, C) : null;
        if (sel.kind === 'cell') return st.mode === 'path' && g && sel.s < g.W * g.H ? cellCard(sel, C) : null;
        return null;
      },
      onPin: () => { if (st.mode === 'game' && T0) syncLeaf(); draw(); }
    });

    /* ---------- links ---------- */
    function encodeGrid() { return `${g.W}x${g.H}~${g.cost.map(c => (c === 0 ? 'x' : c === 5 ? 'm' : c === 10 ? 'w' : '.')).join('')}~${g.start}~${g.goal}`; }
    function decodeGrid(s) {
      try {
        const [wh, cells, a, b] = s.split('~'), [W, H] = wh.split('x').map(Number);
        if (!(W > 2 && H > 2 && W <= 60 && H <= 40 && cells.length === W * H)) return null;
        const gg = A.blank(W, H); gg.cost = [...cells].map(ch => (ch === 'x' || ch === '#' ? 0 : ch === 'm' ? 5 : ch === 'w' ? 10 : 1)); gg.start = +a; gg.goal = +b;
        if (!(gg.start >= 0 && gg.start < W * H && gg.goal >= 0 && gg.goal < W * H)) A.placeEnds(gg);
        return gg;
      } catch (e) { return null; }
    }
    function save() {
      const o = { mode: st.mode };
      if (st.mode === 'path') {
        Object.assign(o, { gen: st.gen, size: st.size, seed: st.seed, diag: st.diag ? 1 : 0, terr: st.terr ? 1 : 0, h: st.h, w: st.w, ww: st.ww });
        if (st.race) { o.race = 1; o.rc = st.racers.join(','); } else o.algo = st.algo;
        if (edited && g) o.g = encodeGrid();
        if (!st.nums) o.nums = 0;
      } else Object.assign(o, { tr: st.tree, gm: st.gm, ord: st.ord, lv: (st.leaves || []).join(',') });
      api.save(o);
    }

    /* ---------- start ---------- */
    if (P.lv) { const lv = P.lv.split(',').map(Number); if (lv.every(v => isFinite(v))) st.leaves = lv.map(v => M.clamp(Math.round(v), -20, 20)); }
    if (P.g) { const gg = decodeGrid(P.g); if (gg) { g = gg; g.diag = st.diag; edited = true; } }
    gMaze.hidden = gAlg.hidden = st.mode !== 'path'; gTree.hidden = st.mode === 'path';
    makeRunner(); buildStage();
    if (st.mode === 'path') { if (!g) newGrid(); else { algUI(); resetRuns(); } } else { algUI(); newTree(false); }
    if (st.mode === 'game') syncLeaf();
    const offR = PG.onResize(L.stage, () => draw()), offT = PG.onTheme(() => draw());
    api.about(`<h2>How to use this lab</h2>
<ul><li><b>Path search.</b> Each search starts at the green S and looks for the red G. Press "Expand one" to take a single cell from the frontier (gold squares), or Play. Explored cells are shaded from teal (early) to purple (late) and numbered in the order they were expanded; the orange line is the path found. Moving onto open ground costs 1, mud 5, water 10; with 8 directions a diagonal move costs √2 times as much and may not cut past a wall.</li>
<li><b>Inspect.</b> Hover or click a cell to read its cost so far g, its heuristic h, the true remaining cost h* and f = g + h, its parent, and why it was expanded at that moment: the numbered dots on the grid were the frontier's best entries then, and the purple dashes trace its path back to the start. Esc clears a pin.</li>
<li><b>Edit.</b> Drag S or G anywhere: after a finished search, every search re-runs at once, so you can watch the path follow. The Wall, Mud, Water and Erase tools paint (drag to paint a line); "New maze" draws another.</li>
<li><b>Race.</b> Tick race mode to run two to four searches side by side on the same maze, with nodes expanded, path cost and whether the path is optimal.</li>
<li><b>Game tree.</b> Switch the lab to "Game tree" to step through minimax and alpha-beta pruning on a small tree. Click a node for its value and its α and β at this step, and for the reason a branch was cut. Pin a leaf to change its value.</li></ul>
<h2>Things to try</h2>
<ul><li><b>Costs matter.</b> Open field with a lake, race breadth-first, uniform cost and A*. Why does breadth-first search wade through the water while the other two walk around it?</li>
<li><b>A good heuristic saves work.</b> A* on a medium maze with the zero heuristic (that is uniform-cost search), then Manhattan. Compare the number of expanded cells: both paths cost the same.</li>
<li><b>Admissibility.</b> Switch to 8 directions and A* with Manhattan on the open field, then with octile. Pin the goal: is the path still optimal? Click cells where the Inspector says h overestimates.</li>
<li><b>Trading quality for speed.</b> Race A* against weighted A* with w = 1, 2, 5 on rooms and doors. How many cells does each expand, and is the path ever worse than w times the optimum?</li>
<li><b>Greedy traps.</b> Draw a U-shaped wall around the goal side facing the start, then run greedy best-first search and A*.</li>
<li><b>Meeting in the middle.</b> Race breadth-first against bidirectional breadth-first on a large empty grid: how many fewer cells does the bidirectional search expand?</li>
<li><b>Pruning.</b> Game tree, textbook values, alpha-beta: which two leaves are never looked at, and why? Then try "Best first" and "Worst first" ordering on the binary depth-4 tree and count the leaves evaluated.</li></ul>
<p>The searches are written from scratch for this page and checked against SciPy: uniform-cost search and A* with every admissible heuristic return the same path cost as SciPy's Dijkstra on the same weighted grid, breadth-first and bidirectional search the fewest moves, weighted A* stays within w times the optimum, and alpha-beta matches a Python reference on the Russell & Norvig tree and on random trees.</p>`);
    return { destroy() { runner && runner.stop(); offR(); offT(); insp.destroy(); cancelAnimationFrame(dsoon); } };
  });
})();
