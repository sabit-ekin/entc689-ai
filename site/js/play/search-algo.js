/* Search and planning lab: the algorithms, with no DOM, so tools/check_playgrounds.py can test them in node.

   Path search on a grid: { W, H, cost: [per cell: 0 wall, 1 open, 5 mud, 10 water], start, goal, diag }
   A move enters a neighbouring cell and costs that cell's cost (times √2 for a diagonal move when diag is on).
   A diagonal move may not cut a corner: both cells beside it must be open (not walls).
   Every search is a stepper: step() expands one node and records why it was chosen, so the page can scrub and
   explain. Game trees: minimax and alpha-beta as a list of events (enter, leaf, update, prune, exit). */
(function (root, factory) {
  const node = typeof module === 'object' && module.exports;
  const A = factory(node ? require('./pgmath.js') : root.PGM);
  if (node) module.exports = A; else (root.PGA = root.PGA || {}).search = A;
})(typeof self !== 'undefined' ? self : this, function (M) {
  'use strict';
  const SQ2 = Math.SQRT2;
  const DIR4 = [[0, -1], [1, 0], [0, 1], [-1, 0]], DIR8 = DIR4.concat([[1, -1], [1, 1], [-1, 1], [-1, -1]]);
  const TERRAIN = { 1: 'open', 5: 'mud', 10: 'water' };

  /* ---------- the grid graph ---------- */
  function neighbors(g, s) {
    const x = s % g.W, y = Math.floor(s / g.W), out = [];
    const open = (a, b) => a >= 0 && b >= 0 && a < g.W && b < g.H && g.cost[b * g.W + a] > 0;
    for (const [dx, dy] of g.diag ? DIR8 : DIR4) {
      const nx = x + dx, ny = y + dy;
      if (!open(nx, ny)) continue;
      const d = dx && dy;
      if (d && !(open(x + dx, y) && open(x, y + dy))) continue;   // no corner cutting
      const s2 = ny * g.W + nx;
      out.push({ s: s2, c: g.cost[s2] * (d ? SQ2 : 1), d: !!d });
    }
    return out;
  }
  const HEUR = {
    manhattan: { name: 'Manhattan |dx| + |dy|', f: (dx, dy) => dx + dy },
    euclid: { name: 'Euclidean √(dx² + dy²)', f: (dx, dy) => Math.sqrt(dx * dx + dy * dy) },
    chebyshev: { name: 'Chebyshev max(|dx|, |dy|)', f: (dx, dy) => Math.max(dx, dy) },
    octile: { name: 'Octile max + (√2 − 1) min', f: (dx, dy) => Math.max(dx, dy) + (SQ2 - 1) * Math.min(dx, dy) },
    zero: { name: 'Zero (h = 0)', f: () => 0 }
  };
  // the heuristic distance from s to the goal, in units of the cheapest cell (cost 1)
  function hval(g, key, s) { const dx = Math.abs(s % g.W - g.goal % g.W), dy = Math.abs(Math.floor(s / g.W) - Math.floor(g.goal / g.W)); return HEUR[key].f(dx, dy); }
  // is h a lower bound on the true remaining cost (admissible) and does it obey h(s) ≤ c(s, s') + h(s') (consistent)?
  function admissible(key, diag) { return key !== 'manhattan' || !diag; }

  /* ---------- a binary heap keyed by [priority, tie, order] ---------- */
  function heap() {
    const a = [];
    const less = (p, q) => p.k < q.k || (p.k === q.k && (p.t < q.t || (p.t === q.t && p.o < q.o)));
    return {
      a, get size() { return a.length; },
      push(e) { a.push(e); let i = a.length - 1; while (i) { const j = (i - 1) >> 1; if (!less(a[i], a[j])) break; [a[i], a[j]] = [a[j], a[i]]; i = j; } },
      pop() { const top = a[0], last = a.pop(); if (a.length) { a[0] = last; let i = 0; for (;;) { const l = 2 * i + 1, r = l + 1; let m = i; if (l < a.length && less(a[l], a[m])) m = l; if (r < a.length && less(a[r], a[m])) m = r; if (m === i) break; [a[i], a[m]] = [a[m], a[i]]; i = m; } } return top; },
      sorted(n) { return a.slice().sort((p, q) => (less(p, q) ? -1 : less(q, p) ? 1 : 0)).slice(0, n); }
    };
  }

  const ALGOS = {
    bfs: 'Breadth-first search', dfs: 'Depth-first search', ucs: 'Uniform-cost search (Dijkstra)', greedy: 'Greedy best-first search', astar: 'A* search', bibfs: 'Bidirectional breadth-first search'
  };
  /* A search, one expansion per step(). o: { h: heuristic key, w: weight for A* (1 = plain A*) }
     State per cell: g (best known cost), parent, closed order (expansion number, −1 if not expanded), info (the
     snapshot at expansion: the frontier's best entries and their priorities). */
  function create(g, algo, o) {
    o = o || {};
    const n = g.W * g.H, hk = o.h || 'manhattan', w = algo === 'astar' ? (o.w == null ? 1 : o.w) : 1;
    const S = {
      algo, g, hk, w, n, G: new Float64Array(n).fill(Infinity), parent: new Int32Array(n).fill(-1), order: new Int32Array(n).fill(-1),
      seen: new Uint8Array(n), info: new Array(n).fill(null), expanded: 0, pushes: 0, done: false, found: false, path: [], cost: NaN, maxFrontier: 0, side: null
    };
    const H = s => (algo === 'greedy' || algo === 'astar' ? hval(g, hk, s) : 0);
    S.H = H;
    S.pri = (gg, s) => (algo === 'ucs' ? gg : algo === 'greedy' ? H(s) : algo === 'astar' ? gg + w * H(s) : 0);
    if (g.start < 0 || g.goal < 0 || g.cost[g.start] <= 0 || g.cost[g.goal] <= 0) { S.done = true; S.err = 'Place a start and a goal on open cells.'; S.step = () => false; return S; }
    S.G[g.start] = 0; S.seen[g.start] = 1;
    const finish = goal => {
      S.done = true; S.found = goal >= 0;
      if (goal >= 0) { const p = []; for (let s = goal; s >= 0; s = S.parent[s]) p.push(s); S.path = p.reverse(); S.cost = pathCost(g, S.path); }
    };
    if (algo === 'bibfs') return bidir(S, g, finish);
    let fr;
    if (algo === 'bfs' || algo === 'dfs') fr = { a: [{ s: g.start, g: 0, o: 0 }], head: 0 };
    else { fr = heap(); fr.push({ s: g.start, g: 0, k: S.pri(0, g.start), t: H(g.start), o: 0 }); }
    S.frontier = fr;
    const live = () => (algo === 'bfs' ? fr.a.slice(fr.head) : algo === 'dfs' ? fr.a.slice().reverse() : fr.a).filter(e => S.order[e.s] < 0 && (algo === 'bfs' || algo === 'dfs' || e.g === S.G[e.s]));
    S.live = live;
    // the frontier entries in the order the algorithm will take them (top n), for the Inspector
    S.top = nTop => {
      if (algo === 'bfs') return live().slice(0, nTop);
      if (algo === 'dfs') { const out = [], used = new Set(); for (const e of live()) { if (used.has(e.s)) continue; used.add(e.s); out.push(e); if (out.length >= nTop) break; } return out; }
      return fr.sorted(fr.size).filter(e => S.order[e.s] < 0 && e.g === S.G[e.s]).slice(0, nTop);
    };
    S.step = function () {
      if (S.done) return false;
      let e = null;
      const snap = S.top(6), size = live().length;
      for (;;) {
        if (algo === 'bfs') { if (fr.head >= fr.a.length) break; e = fr.a[fr.head++]; }
        else if (algo === 'dfs') { if (!fr.a.length) break; e = fr.a.pop(); }
        else { if (!fr.size) break; e = fr.pop(); }
        if (S.order[e.s] >= 0 || (algo !== 'bfs' && algo !== 'dfs' && e.g !== S.G[e.s])) { e = null; continue; }   // stale or already expanded
        break;
      }
      if (!e) { finish(-1); return false; }
      const s = e.s;
      S.order[s] = S.expanded++;
      if (algo === 'dfs') { S.G[s] = e.g; S.parent[s] = e.p == null ? -1 : e.p; }
      S.info[s] = { order: S.order[s], g: S.G[s], h: H(s), pri: algo === 'bfs' || algo === 'dfs' ? null : S.pri(S.G[s], s), frontier: snap, size, depth: e.depth || 0 };
      if (s === g.goal) { finish(s); return false; }
      const nb = neighbors(g, s);
      if (algo === 'dfs') {
        // push in reverse so the first neighbour (up, then clockwise) is expanded first; a cell may be pushed again
        // from a later parent, and the last push wins (it is on top of the stack)
        for (let i = nb.length - 1; i >= 0; i--) { const v = nb[i]; if (S.order[v.s] >= 0) continue; S.seen[v.s] = 1; fr.a.push({ s: v.s, g: S.G[s] + v.c, p: s, o: ++S.pushes, depth: (e.depth || 0) + 1 }); }
      } else if (algo === 'bfs') {
        for (const v of nb) { if (S.seen[v.s]) continue; S.seen[v.s] = 1; S.G[v.s] = S.G[s] + v.c; S.parent[v.s] = s; fr.a.push({ s: v.s, g: S.G[v.s], o: ++S.pushes, depth: (e.depth || 0) + 1 }); }
      } else {
        for (const v of nb) {
          if (S.order[v.s] >= 0) continue;                // no re-expansion (graph search)
          const ng = S.G[s] + v.c;
          if (ng < S.G[v.s] - 1e-12) { S.G[v.s] = ng; S.parent[v.s] = s; S.seen[v.s] = 1; fr.push({ s: v.s, g: ng, k: S.pri(ng, v.s), t: H(v.s), o: ++S.pushes }); }
        }
      }
      S.maxFrontier = Math.max(S.maxFrontier, live().length);
      return true;
    };
    S.inFrontier = () => { const m = new Set(); for (const e of live()) m.add(e.s); return m; };
    return S;
  }
  // bidirectional breadth-first search: grow one layer at a time from the side with the smaller frontier; when the
  // layers touch, finish that layer and keep the shortest meeting (optimal in number of moves)
  function bidir(S, g, finish) {
    const n = S.n, d = [new Int32Array(n).fill(-1), new Int32Array(n).fill(-1)], par = [new Int32Array(n).fill(-1), new Int32Array(n).fill(-1)];
    d[0][g.start] = 0; d[1][g.goal] = 0;
    const layer = [[g.start], [g.goal]], next = [[], []];
    S.sideOf = new Int8Array(n).fill(-1); S.d = d; S.par = par;
    S.seen[g.goal] = 1;
    let side = 0, idx = 0, best = Infinity, meet = null;
    if (g.start === g.goal) { finish(g.goal); return S; }
    S.top = nTop => layer[side].slice(idx, idx + nTop).map(s => ({ s, g: d[side][s], side }));
    S.inFrontier = () => new Set(layer[0].slice(side === 0 ? idx : 0).concat(next[0], layer[1].slice(side === 1 ? idx : 0), next[1]));
    S.live = () => [...S.inFrontier()].map(s => ({ s }));
    S.step = function () {
      if (S.done) return false;
      if (idx >= layer[side].length) {
        // the layer is finished
        if (meet) { const p = []; for (let s = meet[0]; s >= 0; s = par[0][s]) p.push(s); p.reverse(); for (let s = meet[1]; s >= 0; s = par[1][s]) p.push(s); S.path = p; S.done = true; S.found = true; S.cost = pathCost(g, S.path); return false; }
        layer[side] = next[side]; next[side] = []; idx = 0;
        side = layer[0].length <= layer[1].length ? 0 : 1;
        if (!layer[0].length && !layer[1].length) { finish(-1); return false; }
        if (!layer[side].length) side = 1 - side;
        if (!layer[side].length) { finish(-1); return false; }
      }
      const snap = S.top(6), u = layer[side][idx++];
      S.order[u] = S.expanded++; S.sideOf[u] = side;
      S.info[u] = { order: S.order[u], g: d[side][u], h: 0, pri: null, frontier: snap, size: layer[side].length - idx + 1, side, depth: d[side][u] };
      for (const v of neighbors(g, u)) {
        if (d[1 - side][v.s] >= 0) {   // the other search has reached v: a full path
          const len = d[side][u] + 1 + d[1 - side][v.s];
          if (len < best) { best = len; meet = side === 0 ? [u, v.s] : [v.s, u]; }
        }
        if (d[side][v.s] >= 0) continue;
        d[side][v.s] = d[side][u] + 1; par[side][v.s] = u; S.seen[v.s] = 1; next[side].push(v.s);
        if (S.G[v.s] === Infinity) { S.G[v.s] = d[side][v.s]; S.parent[v.s] = u; }
      }
      S.meet = meet; S.best = best; S.side = side;
      return true;
    };
    return S;
  }
  function pathCost(g, p) {
    let c = 0;
    for (let i = 1; i < p.length; i++) { const a = p[i - 1], b = p[i], diag = a % g.W !== b % g.W && Math.floor(a / g.W) !== Math.floor(b / g.W); c += g.cost[b] * (diag ? SQ2 : 1); }
    return c;
  }
  // the true cheapest cost from every cell to the goal (Dijkstra backwards from the goal): h*(s), the bound an
  // admissible heuristic must stay under
  function costToGo(g) {
    const n = g.W * g.H, D = new Float64Array(n).fill(Infinity);
    if (g.goal < 0 || g.cost[g.goal] <= 0) return D;
    const q = heap(); D[g.goal] = 0; q.push({ s: g.goal, k: 0, t: 0, o: 0 }); let o = 0;
    while (q.size) {
      const e = q.pop(); if (e.k > D[e.s]) continue;
      for (const v of neighbors(g, e.s)) {   // moves are symmetric in shape; the move v → e.s costs cost[e.s] (× √2)
        const c = D[e.s] + g.cost[e.s] * (v.d ? SQ2 : 1);
        if (c < D[v.s] - 1e-12) { D[v.s] = c; q.push({ s: v.s, k: c, t: 0, o: ++o }); }
      }
    }
    return D;
  }
  function run(g, algo, o, cap) { const S = create(g, algo, o); let i = 0; while (S.step() && i++ < (cap || 1e7)); return S; }

  /* ---------- maze generators (seeded) ---------- */
  function blank(W, H) { return { W, H, cost: new Array(W * H).fill(1), start: -1, goal: -1, diag: false }; }
  function placeEnds(g) {
    const open = s => g.cost[s] > 0;
    let st = -1, go = -1;
    for (let d = 0; d < g.W + g.H && st < 0; d++) for (let x = 0; x <= d; x++) { const y = d - x; if (x < g.W && y < g.H && open(y * g.W + x)) { st = y * g.W + x; break; } }
    for (let d = 0; d < g.W + g.H && go < 0; d++) for (let x = 0; x <= d; x++) { const y = d - x, xx = g.W - 1 - x, yy = g.H - 1 - y; if (xx >= 0 && yy >= 0 && open(yy * g.W + xx)) { go = yy * g.W + xx; break; } }
    g.start = st; g.goal = go; return g;
  }
  function mazeDFS(W, H, seed, braid) {
    const g = blank(W, H), r = M.rng(seed); g.cost.fill(0);
    const cw = Math.floor((W - 1) / 2), ch = Math.floor((H - 1) / 2), seen = new Uint8Array(cw * ch), stack = [[0, 0]];
    const at = (cx, cy) => (2 * cy + 1) * W + (2 * cx + 1);
    seen[0] = 1; g.cost[at(0, 0)] = 1;
    while (stack.length) {
      const [cx, cy] = stack[stack.length - 1], opts = DIR4.filter(([dx, dy]) => { const nx = cx + dx, ny = cy + dy; return nx >= 0 && ny >= 0 && nx < cw && ny < ch && !seen[ny * cw + nx]; });
      if (!opts.length) { stack.pop(); continue; }
      const [dx, dy] = opts[Math.floor(r() * opts.length)], nx = cx + dx, ny = cy + dy;
      seen[ny * cw + nx] = 1; g.cost[at(nx, ny)] = 1; g.cost[(2 * cy + 1 + dy) * W + (2 * cx + 1 + dx)] = 1; stack.push([nx, ny]);
    }
    // knock out a few walls between cells, so there are loops and more than one route
    const b = braid == null ? 0.1 : braid;
    for (let y = 1; y < H - 1; y++) for (let x = 1; x < W - 1; x++) {
      const s = y * W + x; if (g.cost[s]) continue;
      const hor = g.cost[s - 1] && g.cost[s + 1] && !g.cost[s - W] && !g.cost[s + W], ver = g.cost[s - W] && g.cost[s + W] && !g.cost[s - 1] && !g.cost[s + 1];
      if ((hor || ver) && r() < b) g.cost[s] = 1;
    }
    return placeEnds(g);
  }
  function obstacles(W, H, seed, p) {
    const g = blank(W, H), r = M.rng(seed);
    for (let s = 0; s < W * H; s++) if (r() < (p == null ? 0.28 : p)) g.cost[s] = 0;
    g.cost[0] = g.cost[1] = g.cost[W] = 1; g.cost[W * H - 1] = g.cost[W * H - 2] = g.cost[W * H - 1 - W] = 1;
    return placeEnds(g);
  }
  function rooms(W, H, seed) {
    const g = blank(W, H), r = M.rng(seed), xs = [], ys = [];
    for (let x = 6; x < W - 3; x += 6 + Math.floor(r() * 3)) xs.push(x);
    for (let y = 5; y < H - 3; y += 5 + Math.floor(r() * 3)) ys.push(y);
    for (const x of xs) for (let y = 0; y < H; y++) g.cost[y * W + x] = 0;
    for (const y of ys) for (let x = 0; x < W; x++) g.cost[y * W + x] = 0;
    const bx = [0].concat(xs, [W]), by = [0].concat(ys, [H]);
    // a door in most wall segments
    for (const x of xs) for (let j = 0; j + 1 < by.length; j++) { if (r() < 0.25) continue; const y = by[j] + 1 + Math.floor(r() * Math.max(1, by[j + 1] - by[j] - 2)); if (y < H) g.cost[y * W + x] = 1; }
    for (const y of ys) for (let i = 0; i + 1 < bx.length; i++) { if (r() < 0.25) continue; const x = bx[i] + 1 + Math.floor(r() * Math.max(1, bx[i + 1] - bx[i] - 2)); if (x < W) g.cost[y * W + x] = 1; }
    placeEnds(g);
    // make sure the goal is reachable: open doors until it is
    for (let k = 0; k < 200 && !run(g, 'bfs').found; k++) { const s = Math.floor(r() * W * H); if (!g.cost[s]) g.cost[s] = 1; }
    return g;
  }
  function field(W, H, seed) {
    const g = blank(W, H), r = M.rng(seed);
    // a lake (water) ringed by mud between the start (left) and the goal (right), and two short walls
    const cx = W * (0.45 + 0.1 * r()), cy = H * (0.42 + 0.16 * r()), rx = W * 0.2, ry = H * 0.3;
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const s = y * W + x, e = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2;
      if (e < 1) g.cost[s] = 10; else if (e < 1.9) g.cost[s] = 5;
    }
    const wx = Math.floor(W * 0.18); for (let y = 0; y < Math.floor(H * 0.3); y++) g.cost[y * W + wx] = 0;
    const wx2 = Math.floor(W * 0.8); for (let y = Math.ceil(H * 0.7); y < H; y++) g.cost[y * W + wx2] = 0;
    const my = Math.floor(H / 2); g.start = my * W + 1; g.goal = my * W + W - 2; g.cost[g.start] = g.cost[g.goal] = 1;
    return g;
  }
  // sprinkle blobs of mud and water on open cells
  function terrain(g, seed, k) {
    const r = M.rng(seed * 17 + 3);
    for (let b = 0; b < (k || 6); b++) {
      const cx = Math.floor(r() * g.W), cy = Math.floor(r() * g.H), rad = 1.2 + 2.2 * r(), c = r() < 0.5 ? 5 : 10;
      for (let y = 0; y < g.H; y++) for (let x = 0; x < g.W; x++) { const s = y * g.W + x; if (g.cost[s] > 0 && s !== g.start && s !== g.goal && (x - cx) ** 2 + (y - cy) ** 2 <= rad * rad) g.cost[s] = c; }
    }
    return g;
  }
  const GENS = { maze: 'Random maze (depth-first)', obstacles: 'Random obstacles', rooms: 'Rooms and doors', field: 'Open field with a lake', empty: 'Empty' };
  function generate(kind, W, H, seed) {
    if (kind === 'maze') return mazeDFS(W, H, seed);
    if (kind === 'obstacles') return obstacles(W, H, seed);
    if (kind === 'rooms') return rooms(W, H, seed);
    if (kind === 'field') return field(W, H, seed);
    return placeEnds(blank(W, H));
  }

  /* ---------- game trees: minimax and alpha-beta ---------- */
  // a complete tree with branching b and depth d; nodes in level order, leaves carry values; the root is MAX
  function tree(b, d, leaves) {
    const nodes = [{ id: 0, depth: 0, parent: -1, kids: [] }];
    for (let i = 0; i < nodes.length; i++) { const nd = nodes[i]; if (nd.depth < d) for (let k = 0; k < b; k++) { const c = { id: nodes.length, depth: nd.depth + 1, parent: i, kids: [] }; nd.kids.push(c.id); nodes.push(c); } }
    const lv = nodes.filter(nd => !nd.kids.length);
    lv.forEach((nd, i) => { nd.leaf = i; nd.value = leaves[i]; });
    nodes.forEach(nd => (nd.max = nd.depth % 2 === 0));
    return { b, d, nodes, leaves: lv.map(nd => nd.id) };
  }
  function minimaxValue(T, id) { const nd = T.nodes[id]; if (!nd.kids.length) return nd.value; const v = nd.kids.map(k => minimaxValue(T, k)); return nd.max ? Math.max(...v) : Math.min(...v); }
  // the order in which a node's children are searched: as drawn, best first (by true value: the ideal ordering) or worst first
  function childOrder(T, nd, ord) {
    const kids = nd.kids.slice();
    if (ord === 'best' || ord === 'worst') { const v = new Map(kids.map(k => [k, minimaxValue(T, k)])); kids.sort((a, b) => { const d = (v.get(b) - v.get(a)) * (nd.max ? 1 : -1) * (ord === 'best' ? 1 : -1); return d || a - b; }); }
    return kids;
  }
  /* Russell & Norvig's ALPHA-BETA-SEARCH: MAX-VALUE returns as soon as v ≥ β, MIN-VALUE as soon as v ≤ α.
     With prune false it is plain minimax (same events, never cuts). Returns the value and the event list. */
  function alphabeta(T, o) {
    o = o || {}; const prune = o.prune !== false, ord = o.order || 'given', ev = [], visitedLeaves = [];
    function val(id, a, b) {
      const nd = T.nodes[id];
      ev.push({ type: 'enter', node: id, alpha: a, beta: b });
      if (!nd.kids.length) { visitedLeaves.push(nd.leaf); ev.push({ type: 'leaf', node: id, value: nd.value, alpha: a, beta: b }); return nd.value; }
      let v = nd.max ? -Infinity : Infinity;
      const kids = childOrder(T, nd, ord);
      for (let i = 0; i < kids.length; i++) {
        const cv = val(kids[i], a, b);
        const before = v;
        v = nd.max ? Math.max(v, cv) : Math.min(v, cv);
        if (prune && (nd.max ? v >= b : v <= a)) {
          // (a cut at the last child skips nothing: then it is an ordinary return)
          const rest = kids.slice(i + 1);
          ev.push({ type: 'update', node: id, child: kids[i], cv, v, prev: before, alpha: a, beta: b });
          if (rest.length) ev.push({ type: 'prune', node: id, pruned: rest, v, alpha: a, beta: b });
          ev.push({ type: 'exit', node: id, value: v, alpha: a, beta: b, cut: rest.length > 0 });
          return v;
        }
        if (nd.max) a = Math.max(a, v); else b = Math.min(b, v);
        ev.push({ type: 'update', node: id, child: kids[i], cv, v, prev: before, alpha: a, beta: b });
      }
      ev.push({ type: 'exit', node: id, value: v, alpha: a, beta: b });
      return v;
    }
    const value = val(0, -Infinity, Infinity);
    return { value, events: ev, visitedLeaves, order: ord };
  }
  // the state of every node after the first k events: value so far, α, β, done, pruned, current
  function replay(T, events, k) {
    const st = T.nodes.map(nd => ({ v: null, alpha: null, beta: null, visited: false, done: false, pruned: false, prunedBy: null, cut: false, visitOrder: null, lastEvent: null }));
    let cur = -1, n = 0;
    const markPruned = (id, by) => { st[id].pruned = true; st[id].prunedBy = by; for (const c of T.nodes[id].kids) markPruned(c, by); };
    for (let i = 0; i < Math.min(k, events.length); i++) {
      const e = events[i], s = st[e.node];
      s.lastEvent = i;
      if (e.type === 'enter') { s.visited = true; s.alpha = e.alpha; s.beta = e.beta; s.v = T.nodes[e.node].kids.length ? (T.nodes[e.node].max ? -Infinity : Infinity) : null; s.visitOrder = n++; cur = e.node; }
      else if (e.type === 'leaf') { s.v = e.value; s.done = true; cur = e.node; }
      else if (e.type === 'update') { s.v = e.v; s.alpha = e.alpha; s.beta = e.beta; cur = e.node; }
      else if (e.type === 'prune') { for (const c of e.pruned) markPruned(c, i); cur = e.node; }
      else if (e.type === 'exit') { s.v = e.value; s.done = true; s.cut = !!e.cut; cur = e.node; }
    }
    return { st, cur };
  }

  return { SQ2, DIR4, DIR8, TERRAIN, neighbors, HEUR, hval, admissible, heap, ALGOS, create, run, costToGo, pathCost, blank, placeEnds, mazeDFS, obstacles, rooms, field, terrain, GENS, generate, tree, minimaxValue, childOrder, alphabeta, replay };
});
