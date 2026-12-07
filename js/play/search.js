/* Search and planning lab (#play-search): path search on a grid you can draw (walls, mud, water, draggable start and
   goal) with breadth-first, depth-first, uniform-cost, greedy best-first, A* (five heuristics, weighted) and
   bidirectional search, one at a time or racing side by side; and game-tree search with minimax and alpha-beta.
   The Inspector explains any cell (g, h, f, parent, why it was expanded when it was) or any game-tree node
   (its value, α and β at this step, and why a branch was pruned) from the same objects the canvas draws
   (search-algo.js).
   Modes (the tab bar above the lab, link parameter mx; path search only): Classic is the lab as it was. Detective ranks
   the frontier at the moment a cell was expanded (f = g + w·h with real numbers), traces the path back to the start
   and shows how its cost adds up. Storyteller replays one expansion at a time: take the best cell, test for the goal,
   try each neighbour. Showdown runs two searches on one grid and shows where they part ways. Guess first asks which
   cell comes next before showing the ranking. Your own maze: paint walls, mud and water on any grid. */
(function () {
  'use strict';
  const M = window.PGM, A = window.PGA.search, T = PG.tex, F = PG.fmt, esc = PG.esc;
  const MIXES = [
    ['classic', 'Classic', 'The lab as it was: the grid (or a race of up to four searches) and the Inspector'],
    ['detective', 'Detective', 'Why was this cell expanded? The frontier ranked at that moment with f = g + h, the path back to the start, and how its cost adds up'],
    ['story', 'Storyteller', 'One expansion at a time: take the best cell from the frontier, test for the goal, then try each neighbour'],
    ['showdown', 'Showdown', 'Two searches on the same maze: which cells each one expanded, where they part ways, and why'],
    ['guess', 'Guess first', 'Click the frontier cell you think the search expands next, then see the ranking and keep score']
  ];
  const SOLO = ['bfs', 'dfs', 'ucs', 'greedy', 'astar'];   // one frontier: the searches Detective, Storyteller and Guess first explain
  const ARROW = ['↑', '→', '↓', '←', '↗', '↘', '↙', '↖'];
  const KEYN = al => (al === 'ucs' ? 'g' : al === 'greedy' ? 'h' : al === 'astar' ? 'f' : null);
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
      tree: TREES[P.tr] ? P.tr : 'rn', gm: P.gm === 'mm' ? 'mm' : 'ab', ord: ['given', 'best', 'worst'].includes(P.ord) ? P.ord : 'given', leaves: null, tseed: 1,
      // the mode, the Showdown pair, the Detective's cell (−1: the newest expansion), the Storyteller's stage,
      // and Guess first: the pick (null: not yet), what was hidden (gk), the score and the keyboard cursor
      mx: MIXES.some(x => x[0] === P.mx) && P.mode !== 'game' ? P.mx : 'classic', sa: RACE.includes(P.sa) ? P.sa : 'ucs', sb: RACE.includes(P.sb) ? P.sb : 'astar',
      dc: -1, ss: -1, guess: null, gk: null, gmsg: '', score: [0, 0], gcur: -1
    };
    if (!st.racers.length) st.racers = ['bfs', 'astar'];
    if (st.sa === st.sb) st.sb = st.sa === 'astar' ? 'ucs' : 'astar';
    if (st.mx !== 'classic' && st.mx !== 'showdown' && !SOLO.includes(st.algo)) st.algo = 'bfs';
    const mixOn = () => st.mx !== 'classic', raceOn = () => st.race && st.mx === 'classic';
    const keysNow = () => (st.mx === 'showdown' ? [st.sa, st.sb] : raceOn() ? st.racers : [st.algo]);
    const multi = () => keysNow().length > 1;
    // Guess first hides a cell's numbers until the guess (they would give the answer away); a finished search hides nothing
    const hidden = () => st.mx === 'guess' && st.guess === null && !(S0() && S0().done);
    let g = null, edited = false, runs = [], opt = NaN, h2go = null, finishedBefore = false, algo0 = null, mode0 = null, backTo = false;
    let T0 = null, AB = null, kEv = 0;

    /* ---------- layout ---------- */
    const L = PG.layout(body);
    const grow = PG.grow(body, { stick: st.mx === 'classic' });   // no scrolling inside; a mode's panel grows in the page flow
    const modeBar = PG.modes(body, MIXES, st.mx, v => setMix(v));
    if (!document.getElementById('search-style')) {
      const s = document.createElement('style'); s.id = 'search-style';
      s.textContent = '.pg-stage.se-race2{grid-template-columns:minmax(0,1fr) minmax(0,1fr)}.pg-stage.se-race3,.pg-stage.se-race4{grid-template-columns:minmax(0,1fr) minmax(0,1fr);grid-template-rows:minmax(0,1fr) minmax(0,1fr)}'
        + '.se-alg,.se-h,.se-run,.se-run2{display:flex;flex-direction:column;gap:.55em}.se-alg:empty,.se-h:empty{display:none}.se-chips{display:grid;grid-template-columns:1fr 1fr;gap:.2em .6em}.se-star{color:var(--p-purple);font-weight:700}.se-yes{color:var(--good);font-weight:700}.se-no{color:var(--warn);font-weight:700}.se-why{border-left:3px solid var(--p-purple);padding:.1em 0 .1em .6em;margin:.4em 0}'
        + '.se-run[hidden],.se-chips[hidden]{display:none}.se-mnote{min-height:5.8em}'
        + '.pg-stage.se-mx{grid-template-rows:auto auto;align-content:start}.pg-stage.se-mx .pg-cv{max-height:30em}'
        + '.se-bar{display:flex;gap:.4em;align-items:center;flex-wrap:wrap;margin:.1em 0 .5em;font-size:.9em;color:var(--ink-2)}.se-bar>span{flex-basis:100%}'
        // the verdict keeps room for two lines and the guess area a fixed minimum, so revealing or stepping never moves the page
        + '.se-vd.pg-verdict{font-weight:500;box-sizing:content-box;min-height:2.8em}.se-gw{min-height:17em}'
        + '.se-empty{fill:none;stroke:var(--line);stroke-dasharray:4 3}.pg-n.se-off{opacity:.5}.se-track{fill:none;stroke:var(--line)}.se-seg{opacity:.85}'
        + '.se-leg{display:flex;flex-wrap:wrap;gap:.25em 1em;font-size:.85em;color:var(--ink-2);margin:.1em 0 .4em}.se-leg i{display:inline-block;width:.9em;height:.9em;border-radius:2px;background:var(--c);vertical-align:-.12em;margin-right:.3em}.se-leg i.ln{height:.25em;vertical-align:.2em;width:1.3em}'
        + '@media (max-width:760px){.pg-stage.se-race2,.pg-stage.se-race3,.pg-stage.se-race4{grid-template-columns:minmax(0,1fr);grid-template-rows:none}.pg-stage.se-race2 .pg-cv,.pg-stage.se-race3 .pg-cv,.pg-stage.se-race4 .pg-cv{min-height:62vw}.pg-stage.se-mx .pg-cv{min-height:0}}';
      document.head.appendChild(s);
    }
    const gMode = PG.ui.group(L.rail, '', { lead: true });
    const gRun = PG.ui.group(L.rail, 'Run', { run: true });
    const segLab = PG.ui.seg(gMode, { label: 'Lab', value: st.mode, options: [['path', 'Path search on a grid'], ['game', 'Game tree: minimax and alpha-beta']], onChange: v => { st.mode = v; modeUI(); insp.pin(null); } });
    // a mode explains path search: picking one from the game tree switches the lab back to the grid
    function setMix(v) {
      stopStory();
      insp.hover(null); insp.pin(null);   // before the mode changes, so the old stage is not drawn in the new mode
      st.mx = v; st.dc = -1; st.ss = -1; st.guess = null; st.gk = null; st.gmsg = ''; st.gcur = -1;
      modeBar.set(v); grow.stick(v === 'classic');
      if (v !== 'classic') {
        if (st.mode !== 'path') { mode0 = st.mode; st.mode = 'path'; segLab.set('path', true); }   // remembered: Classic goes back to the game tree
        // these modes follow one frontier, so bidirectional search becomes BFS here and comes back in Classic
        if (v !== 'showdown' && !SOLO.includes(st.algo)) { algo0 = st.algo; st.algo = 'bfs'; }
      } else {
        if (algo0) { if (st.algo === 'bfs') st.algo = algo0; algo0 = null; }
        if (mode0) { st.mode = mode0; segLab.set(mode0, true); mode0 = null; backTo = true; }   // and at the same step
      }
      modeUI(); backTo = false;
    }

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
    const runBox = PG.el(gRun, 'div', 'se-run');
    PG.ui.check(gAlg, { label: 'Expansion order numbers', value: st.nums, onChange: v => { st.nums = v; save(); draw(); } });

    // game mode
    const gTree = PG.ui.group(L.rail, 'Game tree');
    const selTree = PG.ui.select(gTree, { label: 'Tree', value: st.tree, options: Object.entries(TREES).map(([k, v]) => [k, v[2]]), onChange: v => { st.tree = v; st.leaves = null; newTree(); } });
    PG.ui.buttons(gTree, [{ label: 'Random leaves', onClick: () => { st.tseed++; st.leaves = randomLeaves(); newTree(true); } }, { label: 'Textbook values', title: 'Russell & Norvig 3 × 2 tree', onClick: () => { st.tree = 'rn'; selTree.set('rn', true); st.leaves = RN.slice(); newTree(true); } }]);
    PG.ui.seg(gTree, { label: 'Search', value: st.gm, options: [['mm', 'Minimax'], ['ab', 'Alpha-beta pruning']], onChange: v => { st.gm = v; newTree(true); } });
    PG.ui.seg(gTree, { label: 'Move ordering', value: st.ord, options: [['given', 'As drawn'], ['best', 'Best first', 'Search the best child first (ideal ordering, using the true values)'], ['worst', 'Worst first']], onChange: v => { st.ord = v; newTree(true); } });
    const sLeaf = PG.ui.slider(gTree, { label: 'Value of the selected leaf', min: -20, max: 20, step: 1, value: 0, onInput: v => { const s = insp.pinned; if (s && s.kind === 'node' && T0.nodes[s.id] && !T0.nodes[s.id].kids.length) { st.leaves[T0.nodes[s.id].leaf] = v; newTree(false, true); } } });
    const leafNote = PG.ui.note(gTree, 'Click a leaf (square) to pin it, then set its value here.');
    const runBox2 = PG.el(gRun, 'div', 'se-run2');

    const met = PG.ui.metrics(L.rail, ['', '', '']);
    const metNote = PG.ui.note(L.rail, '', 'se-mnote');

    function algUI() {
      algBox.innerHTML = ''; raceBox.innerHTML = ''; hBox.innerHTML = '';
      chkRace.el.hidden = mixOn(); raceBox.hidden = !raceOn();
      if (st.mx === 'showdown') {
        const opts = RACE.map(k => [k, k === 'wastar' ? 'Weighted A*' : A.ALGOS[k === 'wastar' ? 'astar' : k]]);
        // the same A/B cards and colors as the grid: A teal, B purple (dashed path)
        const gA = PG.ui.group(algBox, 'Search A', { ab: 'A', color: 'teal' }), gB = PG.ui.group(algBox, 'Search B (dashed path)', { ab: 'B', color: 'purple' });
        PG.ui.select(gA, { label: 'Algorithm A', value: st.sa, options: opts, onChange: v => { if (v === st.sb) st.sb = st.sa; st.sa = v; insp.pin(null); algUI(); resetRuns(); } });
        PG.ui.select(gB, { label: 'Algorithm B', value: st.sb, options: opts, onChange: v => { if (v === st.sa) st.sa = st.sb; st.sb = v; insp.pin(null); algUI(); resetRuns(); } });
      } else if (!raceOn()) PG.ui.select(algBox, { label: 'Search', value: st.algo, options: Object.entries(A.ALGOS).filter(([k]) => !mixOn() || SOLO.includes(k)), onChange: v => { st.algo = v; insp.pin(null); algUI(); resetRuns(); } });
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
      const usesH = keysNow().some(k => k === 'greedy' || k === 'astar' || k === 'wastar');
      if (usesH) {
        PG.ui.select(hBox, { label: 'Heuristic h', value: st.h, options: Object.entries(A.HEUR).map(([k, v]) => [k, v.name]), onChange: v => { st.h = v; insp.pin(null); algUI(); afterEdit(true); } });
        const adm = A.admissible(st.h, st.diag);
        PG.ui.note(hBox, adm ? 'Admissible with these moves: it never overestimates the remaining cost.' : 'Not admissible with diagonal moves: one diagonal step costs √2 but Manhattan counts 2. A* may return a longer path.');
      }
      const mu = multi();
      if (mu ? keysNow().includes('wastar') : st.algo === 'astar') PG.ui.slider(hBox, { label: mu ? 'Weight w (weighted A*)' : 'Weight w (1 = plain A*)', min: 1, max: 5, step: 0.1, value: mu ? st.ww : st.w, fmt: v => v.toFixed(1), onChange: v => { if (multi()) st.ww = v; else st.w = v; afterEdit(true); } });
    }
    function modeUI() {
      const path = st.mode === 'path';
      gMaze.hidden = gAlg.hidden = !path; gTree.hidden = path; gMode.hidden = mixOn();
      makeRunner(); buildStage();
      if (path) { if (!g) newGrid(); else { algUI(); resetRuns(); } } else newTree(true, backTo && !!T0);
      save();
    }

    /* ---------- runner ---------- */
    let runner = null;
    function makeRunner() {
      if (runner) runner.stop();
      runBox.innerHTML = ''; runBox2.innerHTML = '';
      runBox.hidden = st.mode !== 'path' || st.mx === 'story' || st.mx === 'guess';   // these modes step from their own panel
      runBox2.hidden = st.mode === 'path'; gRun.hidden = runBox.hidden && runBox2.hidden;
      const vis = () => cvs.length && cvs[0].c.visible();
      runner = st.mode === 'path'
        ? PG.runner(runBox, { step: pathStep, reset: () => { finishedBefore = false; resetRuns(); }, draw: frame, toEnd: () => { runs.forEach(r => { let i = 0; while (r.S.step() && i++ < 1e6); }); }, visible: vis, speeds: [['Slow', 0.12], ['Normal', 0.5], ['Fast', 4], ['Max', 60]], speed: 1, stepLabel: 'Expand one' })
        : PG.runner(runBox2, { step: () => { if (kEv >= AB.events.length) return false; kEv++; return kEv < AB.events.length; }, reset: () => { kEv = 0; }, draw: frame, toEnd: () => { kEv = AB.events.length; }, visible: vis, speeds: [['Slow', 0.04], ['Normal', 0.12], ['Fast', 0.6]], speed: 1, stepLabel: 'Next event' });
    }

    /* ---------- path search state ---------- */
    function specOf(k) { if (k === 'wastar') return { algo: 'astar', h: st.h, w: st.ww }; if (k === 'astar') return { algo: 'astar', h: st.h, w: multi() ? 1 : st.w }; return { algo: k, h: st.h, w: 1 }; }
    function newGrid() {
      const [W, H] = SIZES[st.size];
      g = A.generate(st.gen, W, H, st.seed); g.diag = st.diag;
      if (st.terr && st.gen !== 'field') A.terrain(g, st.seed, Math.round(W * H / 80));
      edited = false; finishedBefore = false; insp.pin(null); algUI(); resetRuns();
    }
    function resetRuns() {
      if (runner) runner.stop();
      stopStory();
      g.diag = st.diag;
      runs = keysNow().map(k => ({ key: k, spec: specOf(k), S: A.create(g, specOf(k).algo, specOf(k)) }));
      const ref = A.run(g, 'ucs', {}); opt = ref.found ? ref.cost : NaN;
      h2go = A.costToGo(g);
      st.dc = -1; st.ss = -1; st.guess = null; st.gk = null; st.gmsg = '';
      if (mixOn()) insp.pin(null);   // a pinned box would show the old search's numbers (Classic keeps its pin while you drag)
      // after an edit a finished search re-runs at once, except where the student steps it (Storyteller, Guess first)
      if (finishedBefore && st.mx !== 'story' && st.mx !== 'guess') runs.forEach(r => { let i = 0; while (r.S.step() && i++ < 1e6); });
      if (st.mx === 'guess') guessPrep();
      sizeStage();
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
    let cvs = [], panel = null;
    function buildStage() {
      stopStory();
      L.stage.innerHTML = ''; cvs = []; panel = null;
      L.stage.className = 'pg-stage';
      if (st.mode === 'game') { const c = PG.canvas(L.stage, { label: 'The game tree: MAX and MIN nodes, leaf values, α and β' }); cvs.push({ c, slot: 0 }); attachTree(cvs[0]); return; }
      if (mixOn()) {
        // one grid, and under it the mode's panel (it grows with its content: the page scrolls, not the panel)
        L.stage.classList.add('se-mx');
        const c = PG.canvas(L.stage, { label: st.mx === 'showdown' ? 'The grid: cells expanded by search A only, by B only or by both, and both paths' : 'The grid: walls, terrain, explored cells, the frontier and the path', drag: true });
        cvs.push({ c, slot: 0 }); attachGrid(cvs[0]);
        panel = PG.dpanel(L.stage, { onBox: id => boxClick(id), onHover: id => { if (!hidden()) insp.hover(id ? { kind: 'box', id } : null); } });
        panel.addEventListener('click', e => { const a = e.target.closest('[data-act]'); if (a && panel.contains(a)) act(a.dataset.act); });
        sizeStage();
        return;
      }
      const n = raceOn() ? st.racers.length : 1;
      if (n > 1) L.stage.classList.add('se-race' + n);
      for (let i = 0; i < n; i++) { const c = PG.canvas(L.stage, { label: 'The grid: walls, terrain, explored cells, the frontier and the path', drag: true }); cvs.push({ c, slot: i }); attachGrid(cvs[i]); }
    }
    // in a mode the grid keeps the maze's shape, so stepping never changes the lab's height
    function sizeStage() { if (mixOn() && cvs[0] && g && st.mode === 'path') cvs[0].c.wrap.style.aspectRatio = `${g.W} / ${g.H}`; }

    /* ---------- drawing: grid ---------- */
    function geo(f) { const top = cvs.length > 1 ? 34 : 4, pad = 4, cs = Math.max(3, Math.min((f.w - 2 * pad) / g.W, (f.h - top - pad) / g.H)); return { cs, ox: (f.w - cs * g.W) / 2, oy: top + (f.h - top - pad - cs * g.H) / 2, top }; }
    const cxy = (G, s) => [G.ox + (s % g.W + 0.5) * G.cs, G.oy + (Math.floor(s / g.W) + 0.5) * G.cs];
    function hit(G, p) { const x = Math.floor((p.x - G.ox) / G.cs), y = Math.floor((p.y - G.oy) / G.cs); return x < 0 || y < 0 || x >= g.W || y >= g.H ? -1 : y * g.W + x; }
    const terrFill = (c, C) => (c === 0 ? (C.dark ? PG.mix(C.slate, C.surface, 0.3) : PG.mix(C.slate, C.ink, 0.3)) : c === 5 ? PG.mix(C.surface, C.gold, 0.42) : c === 10 ? PG.mix(C.surface, C.blue, 0.42) : C.surface);
    function terrArt(ctx, x0, y0, cs, c, C) {
      if (c === 10 && cs >= 10) { ctx.strokeStyle = PG.rgba(C.blue, 0.55); ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x0 + cs * 0.2, y0 + cs * 0.8); ctx.quadraticCurveTo(x0 + cs * 0.35, y0 + cs * 0.68, x0 + cs * 0.5, y0 + cs * 0.8); ctx.quadraticCurveTo(x0 + cs * 0.65, y0 + cs * 0.92, x0 + cs * 0.8, y0 + cs * 0.8); ctx.stroke(); }
      if (c === 5 && cs >= 10) { ctx.fillStyle = PG.rgba(C.gold, 0.8); ctx.beginPath(); ctx.arc(x0 + cs * 0.28, y0 + cs * 0.78, cs * 0.06, 0, 7); ctx.arc(x0 + cs * 0.72, y0 + cs * 0.82, cs * 0.06, 0, 7); ctx.fill(); }
    }
    function gridLines(ctx, G, C) { const cs = G.cs; if (cs < 9) return; ctx.strokeStyle = PG.rgba(C.line, 0.7); ctx.lineWidth = 0.6; ctx.beginPath(); for (let x = 0; x <= g.W; x++) { ctx.moveTo(G.ox + x * cs, G.oy); ctx.lineTo(G.ox + x * cs, G.oy + g.H * cs); } for (let y = 0; y <= g.H; y++) { ctx.moveTo(G.ox, G.oy + y * cs); ctx.lineTo(G.ox + g.W * cs, G.oy + y * cs); } ctx.stroke(); }
    function drawPath(ctx, G, p, col, dash, C) {
      if (p.length < 2) return; const cs = G.cs;
      ctx.beginPath(); p.forEach((s, i) => { const [x, y] = cxy(G, s); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
      // dashed: flat caps, so the gaps stay open and a path underneath (Showdown: A under B) shows through them
      const cap = ctx.lineCap; ctx.setLineDash(dash ? [cs * 0.55, cs * 0.35] : []); if (dash) ctx.lineCap = 'butt';
      ctx.strokeStyle = PG.rgba(C.surface, 0.9); ctx.lineWidth = Math.max(3, cs * 0.34); ctx.stroke(); ctx.strokeStyle = col; ctx.lineWidth = Math.max(2, cs * 0.2); ctx.stroke(); ctx.setLineDash([]); ctx.lineCap = cap;
    }
    function drawEnds(ctx, G, C) { const cs = G.cs; for (const [s, col, t] of [[g.start, C.green, 'S'], [g.goal, C.rose, 'G']]) { if (s < 0) continue; const [x, y] = cxy(G, s); ctx.beginPath(); ctx.arc(x, y, Math.max(5, cs * 0.42), 0, 7); ctx.fillStyle = col; ctx.fill(); ctx.strokeStyle = C.surface; ctx.lineWidth = 1.5; ctx.stroke(); if (cs >= 11) PG.text(ctx, t, x, y + 0.5, { C, size: Math.max(8, cs * 0.45), align: 'center', bold: true, color: C.surface }); } }
    function ring(ctx, G, s, col, lw, label, C) {
      const cs = G.cs, x0 = G.ox + (s % g.W) * cs, y0 = G.oy + Math.floor(s / g.W) * cs;
      ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.strokeRect(x0 + 1, y0 + 1, cs - 2, cs - 2);
      if (label) PG.text(ctx, label, x0 + cs / 2, y0 + cs / 2 + 0.5, { C, align: 'center', bold: true, size: Math.max(9, cs * 0.5), color: col, halo: true });
    }
    // what a mode adds to the picture: the chain back to the start from focus, numbered frontier dots, cells the
    // Storyteller has not reached yet in this step (pend: drawn as before it), and rings
    function marks(S, selS) {
      const V = { focus: -1, dots: null, pend: new Set(), rings: [] }, C = PG.col(), a = insp.active();
      const hl = a && a.kind === 'box' && !hidden() ? boxCell(a.id) : -1;
      if (st.mx === 'classic') { V.focus = selS; if (selS >= 0 && S.info[selS]) V.dots = S.info[selS].frontier.map(e => e.s); }
      else if (st.mx === 'detective') { V.focus = subject(); V.dots = A.rank(S, V.focus).map(r => r.s); }
      else if (st.mx === 'story') {
        const n = storyCell();
        if (n >= 0) {
          V.focus = n; V.rings.push([n, C.purple, 3]);
          const cur = stages(S)[st.ss] || '', j = cur.startsWith('st_nb') ? +cur.slice(5) : cur === 'st_after' ? 99 : -1, sl = A.slots(g, n);
          S.info[n].relax.forEach(rl => { if (rl.act === 'push' && sl.findIndex(q => q.s === rl.s) > j) V.pend.add(rl.s); });
        }
      } else if (st.mx === 'guess') {
        if (st.gk) { V.dots = st.gk.rows.map(r => r.s); if (st.gk.pick >= 0) V.rings.push([st.gk.pick, st.gk.ok ? C.green : C.rose, 3.2, 'you']); }
        else if (st.gcur >= 0) V.rings.push([st.gcur, C.ink, 2.2]);
      }
      if (hl >= 0) V.rings.push([hl, C.purple, 3.4]);
      return V;
    }
    function drawGrid(o) {
      if (!o.c.visible()) return;
      if (st.mx === 'showdown') { drawShow(o); return; }
      const f = o.c.fit(), ctx = f.ctx, C = PG.col(), G = geo(f), cs = G.cs, r = runs[o.slot]; o.G = G;
      ctx.fillStyle = C.surface; ctx.fillRect(0, 0, f.w, f.h);
      if (!r) return;
      const S = r.S, front = S.inFrontier ? S.inFrontier() : new Set(), ne = Math.max(1, S.expanded);
      const sel = insp.active(), selS = sel && sel.kind === 'cell' && !hidden() ? sel.s : -1, V = marks(S, selS);
      for (let s = 0; s < g.W * g.H; s++) {
        const x0 = G.ox + (s % g.W) * cs, y0 = G.oy + Math.floor(s / g.W) * cs, c = g.cost[s];
        ctx.fillStyle = terrFill(c, C); ctx.fillRect(x0, y0, cs + 0.5, cs + 0.5);
        if (c > 0 && S.order[s] >= 0) {
          const t = S.order[s] / ne, base = S.algo === 'bibfs' && S.sideOf && S.sideOf[s] === 1 ? C.purple : C.teal;
          ctx.fillStyle = PG.rgba(PG.mix(base, S.algo === 'bibfs' ? base : C.purple, t * 0.8), 0.32 + 0.25 * (1 - t)); ctx.fillRect(x0, y0, cs + 0.5, cs + 0.5);
          if (st.nums && cs >= 17) PG.text(ctx, String(S.order[s] + 1), x0 + cs / 2, y0 + cs / 2, { C, size: Math.min(11, cs * 0.38), align: 'center', color: C.ink, mono: true });
        } else if (c > 0 && front.has(s) && !V.pend.has(s)) {
          ctx.strokeStyle = C.gold; ctx.lineWidth = Math.max(1.5, cs * 0.12); ctx.strokeRect(x0 + cs * 0.12, y0 + cs * 0.12, cs * 0.76, cs * 0.76);
        }
        terrArt(ctx, x0, y0, cs, c, C);
      }
      gridLines(ctx, G, C);
      // why the focus cell: its parent chain, and the frontier ranking at the moment it was expanded
      if (V.focus >= 0 && g.cost[V.focus] > 0) {
        const chain = []; for (let s = V.focus, i = 0; s >= 0 && i < g.W * g.H; s = S.parent[s], i++) chain.push(s);
        if (chain.length > 1) { ctx.beginPath(); chain.forEach((s, i) => { const [x, y] = cxy(G, s); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }); ctx.strokeStyle = PG.rgba(C.purple, 0.85); ctx.lineWidth = Math.max(1.5, cs * 0.12); ctx.setLineDash([cs * 0.3, cs * 0.2]); ctx.stroke(); ctx.setLineDash([]); }
      }
      if (V.dots) V.dots.forEach((s, i) => { const [x, y] = cxy(G, s); ctx.beginPath(); ctx.arc(x, y, Math.max(6, cs * 0.36), 0, 7); ctx.fillStyle = i === 0 ? C.purple : PG.rgba(C.gold, 0.9); ctx.fill(); PG.text(ctx, String(i + 1), x, y + 0.5, { C, size: Math.max(9, cs * 0.4), align: 'center', bold: true, color: C.surface }); });
      drawPath(ctx, G, S.path, C.orange, false, C);
      drawEnds(ctx, G, C);
      V.rings.forEach(([s, col, lw]) => ring(ctx, G, s, col, lw, null, C));
      if (selS >= 0) ring(ctx, G, selS, C.ink, 2.2, null, C);
      if (cvs.length > 1) {
        const ok = S.found && isFinite(opt) ? Math.abs(S.cost - opt) < 1e-9 : null;
        PG.text(ctx, name(r), 8, 10, { C, bold: true, size: 12.5, color: C.ink });
        PG.text(ctx, `${S.expanded} expanded · ${S.found ? 'cost ' + F(S.cost, 1) + (ok ? ' · optimal' : ' · not optimal') : S.done ? 'no path' : 'searching…'}`, 8, 25, { C, size: 11.5, color: ok === false ? C.warn : ok ? C.good : C.ink2 });
      }
      if (S.err) PG.text(ctx, S.err, f.w / 2, f.h / 2, { C, align: 'center', size: 13, halo: true, color: C.ink2 });
    }
    // Showdown: one grid, cells shaded by who expanded them (A only teal, B only purple, both grey), both paths, and
    // the two cells where the searches first chose differently
    function drawShow(o) {
      const f = o.c.fit(), ctx = f.ctx, C = PG.col(), G = geo(f), cs = G.cs; o.G = G;
      ctx.fillStyle = C.surface; ctx.fillRect(0, 0, f.w, f.h);
      if (runs.length < 2) return;
      const SA = runs[0].S, SB = runs[1].S, cmp = A.compare(SA, SB);
      const sel = insp.active(), selS = sel && sel.kind === 'cell' ? sel.s : -1, hl = sel && sel.kind === 'box' ? boxCell(sel.id) : -1;
      for (let s = 0; s < g.W * g.H; s++) {
        const x0 = G.ox + (s % g.W) * cs, y0 = G.oy + Math.floor(s / g.W) * cs, c = g.cost[s];
        ctx.fillStyle = terrFill(c, C); ctx.fillRect(x0, y0, cs + 0.5, cs + 0.5);
        if (c > 0) { const a = SA.order[s] >= 0, b = SB.order[s] >= 0; if (a || b) { ctx.fillStyle = PG.rgba(a && b ? C.slate : a ? C.teal : C.purple, a && b ? 0.4 : 0.5); ctx.fillRect(x0, y0, cs + 0.5, cs + 0.5); } }
        terrArt(ctx, x0, y0, cs, c, C);
      }
      gridLines(ctx, G, C);
      drawPath(ctx, G, SA.path, C.teal, false, C);
      drawPath(ctx, G, SB.path, C.purple, true, C);
      drawEnds(ctx, G, C);
      if (cmp.split >= 0) { ring(ctx, G, cmp.a, C.teal, 3, 'A', C); ring(ctx, G, cmp.b, C.purple, 3, 'B', C); }
      if (hl >= 0) ring(ctx, G, hl, C.purple, 3.4, null, C);
      if (selS >= 0) ring(ctx, G, selS, C.ink, 2.2, null, C);
      if (SA.err) PG.text(ctx, SA.err, f.w / 2, f.h / 2, { C, align: 'center', size: 13, halo: true, color: C.ink2 });
    }
    const name = r => (r.key === 'wastar' ? `Weighted A* (w = ${F(r.spec.w, 1)})` : r.key === 'astar' && r.spec.w > 1 ? `Weighted A* (w = ${F(r.spec.w, 1)})` : A.ALGOS[r.spec.algo].replace(' (Dijkstra)', '')) + (r.spec.algo === 'greedy' || r.spec.algo === 'astar' ? ` · ${HN[st.h]}` : '');

    /* ---------- drawing: game tree ---------- */
    let treeGeo = null;
    // a narrow canvas (a phone) shows one branch of the root at a time, so the leaves keep readable values; the other
    //   branches stay as small stubs beside it (click one to open it). The branch follows the pinned node, else the
    //   current event (Codex review, Dec 2026).
    const branchOf = id => { if (id == null || id <= 0 || !T0.nodes[id]) return null; while (T0.nodes[id].parent > 0) id = T0.nodes[id].parent; return id; };
    let lastB = null;
    function treeLayout(f, cur) {
      const nL = T0.leaves.length, d = T0.d, mx = 48, top = (f.w - 2 * mx) / nL < 24 && T0.nodes[0].kids.length > 1 ? 60 : 40, bot = 40, pos = new Array(T0.nodes.length).fill(null), kids0 = T0.nodes[0].kids;
      const yOf = dp => top + (f.h - top - bot) * dp / d;
      let leaves = T0.leaves, x0 = mx, x1 = f.w - mx, stub = null, focus = null;
      if ((f.w - 2 * mx) / nL < 24 && kids0.length > 1) {
        const pin = insp.pinned && insp.pinned.kind === 'node' ? insp.pinned.id : null;
        focus = branchOf(pin) ?? branchOf(cur) ?? (kids0.includes(lastB) ? lastB : kids0[0]); lastB = focus;
        const sub = new Set(); (function walk(i) { sub.add(i); T0.nodes[i].kids.forEach(walk); })(focus);
        leaves = T0.leaves.filter(id => sub.has(id));
        const bi = kids0.indexOf(focus), nLeft = bi, nRight = kids0.length - 1 - bi;
        x0 = mx + 22 * nLeft; x1 = f.w - mx - 22 * nRight;
        stub = new Set(kids0.filter(k => k !== focus));
        kids0.forEach((k, j) => { if (k !== focus) pos[k] = [j < bi ? mx - 14 + 24 * j : f.w - mx + 14 - 24 * (kids0.length - 1 - j), yOf(1)]; });
      }
      const sp = (x1 - x0) / leaves.length;
      leaves.forEach((id, i) => (pos[id] = [x0 + (i + 0.5) * sp, yOf(d)]));
      for (let i = T0.nodes.length - 1; i >= 0; i--) {
        const nd = T0.nodes[i]; if (!nd.kids.length || (stub && stub.has(i))) continue;
        const xs = nd.kids.filter(k => pos[k] && !(stub && stub.has(k))).map(k => pos[k][0]); if (!xs.length) continue;
        pos[i] = [i === 0 && stub ? f.w / 2 : (Math.min(...xs) + Math.max(...xs)) / 2, yOf(nd.depth)];
      }
      return { pos, r: M.clamp(sp * 0.36, 8, 17), stub, focus };
    }
    function nodeName(id) {
      const nd = T0.nodes[id]; if (nd.parent < 0) return 'root';
      const chain = []; for (let i = id; T0.nodes[i].parent >= 0; i = T0.nodes[i].parent) { const p = T0.nodes[T0.nodes[i].parent]; chain.push(p.kids.indexOf(i)); }
      chain.reverse();
      return chain.map((k, j) => (j % 2 === 0 ? String.fromCharCode(65 + k) : String(k + 1))).join('');
    }
    function drawTree(o) {
      if (!o.c.visible() || !T0) return;
      const { st: ns, cur } = A.replay(T0, AB.events, kEv), sel = insp.active(), selId = sel && sel.kind === 'node' ? sel.id : -1;
      const f = o.c.fit(), ctx = f.ctx, C = PG.col(), Lt = treeLayout(f, cur), { pos, r, stub } = Lt; treeGeo = Lt;
      ctx.fillStyle = C.surface; ctx.fillRect(0, 0, f.w, f.h);
      // levels
      for (let dpt = 0; dpt <= T0.d; dpt++) { const y = T0.nodes.find(nd => nd.depth === dpt && pos[nd.id] && !(stub && stub.has(nd.id))); if (!y) continue; PG.text(ctx, dpt === T0.d ? 'leaves' : dpt % 2 === 0 ? 'MAX' : 'MIN', 6, pos[y.id][1], { C, size: 10.5, bold: true, color: dpt === T0.d ? C.ink2 : dpt % 2 === 0 ? C.blue : C.orange }); }
      // edges
      T0.nodes.forEach(nd => nd.kids.forEach((k, j) => {
        const a = pos[nd.id], b = pos[k], pr = ns[k].pruned;
        if (!a || !b || (stub && stub.has(nd.id))) return;
        ctx.beginPath(); ctx.moveTo(a[0], a[1] + r * 0.6); ctx.lineTo(b[0], b[1] - r * 0.7);
        ctx.strokeStyle = pr ? PG.rgba(C.ink2, 0.25) : ns[k].visited ? C.ink2 : PG.rgba(C.ink2, 0.45); ctx.lineWidth = ns[k].visited && !pr ? 2 : 1.2; ctx.setLineDash(pr ? [3, 3] : []); ctx.stroke(); ctx.setLineDash([]);
        if (pr && !ns[nd.id].pruned) { const mxp = a[0] + (b[0] - a[0]) * 0.45, myp = a[1] + (b[1] - a[1]) * 0.45; ctx.strokeStyle = C.warn; ctx.lineWidth = 2.2; ctx.beginPath(); ctx.moveTo(mxp - 6, myp + 2); ctx.lineTo(mxp + 2, myp - 6); ctx.moveTo(mxp - 2, myp + 6); ctx.lineTo(mxp + 6, myp - 2); ctx.stroke(); }
        if (st.ord !== 'given') { const order = A.childOrder(T0, nd, st.ord).indexOf(k); PG.text(ctx, String(order + 1), a[0] + (b[0] - a[0]) * 0.3 + 6, a[1] + (b[1] - a[1]) * 0.3, { C, size: 10, color: C.purple, bold: true, halo: true }); }
      }));
      // nodes
      T0.nodes.forEach(nd => {
        if (!pos[nd.id]) return;
        if (stub && stub.has(nd.id)) {   // a folded branch: its name and value, click to open it
          const [x, y] = pos[nd.id], s = ns[nd.id], col = nd.max ? C.blue : C.orange;
          ctx.beginPath(); ctx.arc(x, y, 9, 0, 7); ctx.fillStyle = PG.mix(C.surface, col, s.done ? 0.5 : 0.15); ctx.fill(); ctx.setLineDash([3, 2]); ctx.strokeStyle = s.pruned ? PG.rgba(C.ink2, 0.4) : col; ctx.lineWidth = 1.4; ctx.stroke(); ctx.setLineDash([]);
          PG.text(ctx, nodeName(nd.id), x, y + 0.5, { C, size: 9.5, bold: true, align: 'center' });
          PG.text(ctx, s.visited ? inf(s.v) : '…', x, y + 20, { C, size: 10, bold: true, align: 'center', color: C.ink2 });
          if (nd.id === selId) { ctx.beginPath(); ctx.arc(x, y, 13, 0, 7); ctx.strokeStyle = C.purple; ctx.lineWidth = 2; ctx.stroke(); }
          return;
        }
        const [x, y] = pos[nd.id], s = ns[nd.id], leaf = !nd.kids.length, col = leaf ? C.slate : nd.max ? C.blue : C.orange;
        const a = s.pruned ? 0.1 : leaf ? (s.done ? 0.42 : 0.14) : s.done ? 0.62 : s.visited ? 0.36 : 0.14;
        ctx.beginPath();
        if (leaf) ctx.rect(x - r * 0.95, y - r * 0.8, r * 1.9, r * 1.6);
        else if (nd.max) { ctx.moveTo(x, y - r * 1.05); ctx.lineTo(x + r * 1.1, y + r * 0.8); ctx.lineTo(x - r * 1.1, y + r * 0.8); ctx.closePath(); }
        else { ctx.moveTo(x, y + r * 1.05); ctx.lineTo(x + r * 1.1, y - r * 0.8); ctx.lineTo(x - r * 1.1, y - r * 0.8); ctx.closePath(); }
        ctx.fillStyle = PG.mix(C.surface, col, a); ctx.fill(); ctx.strokeStyle = s.pruned ? PG.rgba(C.ink2, 0.35) : col; ctx.lineWidth = leaf && s.done ? 2.2 : 1.4; ctx.stroke();
        const txt = leaf ? String(nd.value) : s.visited ? inf(s.v) : '';
        if (txt) PG.text(ctx, txt, x, y + (leaf ? 0.5 : nd.max ? r * 0.18 : -r * 0.18), { C, size: Math.max(9, Math.min(13, r * 0.8)), align: 'center', bold: true, color: s.pruned ? PG.rgba(C.ink2, 0.6) : C.ink });
        if (!leaf && s.visited && st.gm === 'ab' && (!stub || nd.id === cur || nd.id === selId || nd.id === 0)) PG.text(ctx, `α ${inf(s.alpha)} β ${inf(s.beta)}`, x + r * 1.2, y - r * 0.9, { C, size: 10, align: 'left', color: s.pruned ? PG.rgba(C.ink2, 0.5) : C.ink2, mono: true, halo: true });
        if (nd.id === cur && kEv > 0 && kEv < AB.events.length) { ctx.beginPath(); ctx.arc(x, y, r * 1.45, 0, 7); ctx.strokeStyle = C.gold; ctx.lineWidth = 3; ctx.stroke(); }
        if (nd.id === selId) { ctx.beginPath(); ctx.arc(x, y, r * 1.7, 0, 7); ctx.strokeStyle = C.purple; ctx.lineWidth = 2.2; ctx.setLineDash([4, 3]); ctx.stroke(); ctx.setLineDash([]); }
      });
      const e = AB.events[kEv - 1];
      PG.text(ctx, kEv === 0 ? 'Press Next event or Play to start at the root.' : `Event ${kEv} of ${AB.events.length}: ${describe(e, true)}`, 10, 14, { C, size: 12, bold: true, color: C.ink });
      if (stub) PG.text(ctx, `Branch ${nodeName(Lt.focus)} shown · tap a dashed circle to open another`, 10, 29, { C, size: 10.5, color: C.ink2 });
      if (st.gm === 'ab') PG.text(ctx, f.w < 560 ? 'α: MAX’s guarantee · β: MIN’s · cut once α ≥ β' : 'α: what MAX can already guarantee · β: what MIN can guarantee · cut once α ≥ β', 10, f.h - 12, { C, size: 10.5, color: C.ink2 });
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

    function draw() { if (st.mode === 'game') cvs.forEach(drawTree); else if (g) cvs.forEach(drawGrid); }
    let lastRefresh = 0;
    function frame(force) {
      draw(); metrics(); renderPanel();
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
        click: p => { if (st.tool !== 'inspect' || !o.G) return; cellClick(o, hit(o.G, p)); },
        hover: p => {
          if (st.tool !== 'inspect' || !o.G) return; const s = hit(o.G, p);
          // Guess first: before the reveal a cell's numbers would give the answer away, so hovering shows nothing
          if (hidden()) { el.style.cursor = s >= 0 && runs[0] && runs[0].S.inFrontier().has(s) ? 'pointer' : s === g.start || s === g.goal ? 'grab' : 'default'; return; }
          el.style.cursor = s === g.start || s === g.goal ? 'grab' : 'default'; insp.hover(s >= 0 ? { kind: 'cell', id: o.slot + ':' + s, s, slot: o.slot } : null); if (!insp.pinned) drawSoon();
        },
        leave: () => { if (hidden()) return; insp.hover(null); drawSoon(); }
      });
      el.addEventListener('keydown', e => {
        const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key], cur = insp.pinned && insp.pinned.kind === 'cell' ? insp.pinned.s : g.start;
        if (hidden()) {   // Guess first: the arrow keys move a cursor, Enter guesses the cell under it
          const c0 = st.gcur >= 0 ? st.gcur : g.start;
          if (d) { e.preventDefault(); st.gcur = M.clamp(Math.floor(c0 / g.W) + d[1], 0, g.H - 1) * g.W + M.clamp(c0 % g.W + d[0], 0, g.W - 1); draw(); }
          else if ((e.key === 'Enter' || e.key === ' ') && st.gcur >= 0) { e.preventDefault(); guessAt(st.gcur); }
          return;
        }
        if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); insp.pin({ kind: 'cell', id: o.slot + ':' + g.goal, s: g.goal, slot: o.slot }); draw(); }
        else if (d) { e.preventDefault(); const x = M.clamp(cur % g.W + d[0], 0, g.W - 1), y = M.clamp(Math.floor(cur / g.W) + d[1], 0, g.H - 1), s = y * g.W + x; insp.pin({ kind: 'cell', id: o.slot + ':' + s, s, slot: o.slot }); draw(); }
      });
    }
    function attachTree(o) {
      const el = o.c.el;
      const at = p => { if (!treeGeo) return null; let b = -1, bd = Math.max(13, treeGeo.r * 1.6); treeGeo.pos.forEach((q, i) => { if (!q) return; const d = Math.hypot(q[0] - p.x, q[1] - p.y); if (d < bd) { bd = d; b = i; } }); return b >= 0 ? { kind: 'node', id: b } : null; };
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

    /* ---------- the modes: the panel under the grid, the Storyteller's steps, the guess ---------- */
    const xy = s => `(${s % g.W + 1}, ${Math.floor(s / g.W) + 1})`;
    const S0 = () => (runs[0] ? runs[0].S : null);
    const selBox = () => { const a = insp.active(); return a && a.kind === 'box' ? a.id : null; };
    const hd = (t, extra) => `<p class="pg-dh">${t}${extra ? ` <span>· ${extra}</span>` : ''}</p>`;
    const ACTC = { push: 'green', better: 'teal', worse: 'slate', closed: 'slate', seen: 'slate', again: 'orange' };
    const FRONT = { bfs: 'Breadth-first search keeps its frontier in a queue: first in, first out.', dfs: 'Depth-first search keeps its frontier on a stack: last in, first out.', ucs: 'Uniform-cost search keeps its frontier in a priority queue ordered by g, the cost so far.', greedy: 'Greedy best-first search keeps its frontier in a priority queue ordered by h, the estimate of the cost to the goal.', astar: 'A* keeps its frontier in a priority queue ordered by f = g + h.' };
    const hint = S => ({ bfs: 'Breadth-first search takes the oldest cell in its queue.', dfs: 'Depth-first search takes the newest cell on its stack.', ucs: 'Uniform-cost search takes the lowest g: the cheapest path so far.', greedy: 'Greedy best-first search takes the lowest h: the cell that looks closest to the goal.', astar: `A* takes the lowest f = g + ${S.w > 1 ? F(S.w, 1) + '·' : ''}h.` })[S.algo] || '';
    // the cell the Detective explains: the one clicked, or else the newest expansion (−1 before the first)
    function subject() { const S = S0(); if (!S) return -1; return st.dc >= 0 && S.order[st.dc] >= 0 ? st.dc : S.seq.length ? S.seq[S.seq.length - 1] : -1; }
    const chainCell = () => { const s = subject(); return s >= 0 ? s : g.start; };
    function storyCell() { const S = S0(); return st.mx === 'story' && S && st.ss >= 0 && S.seq.length ? S.seq[S.seq.length - 1] : -1; }
    // the Storyteller's steps for the newest expansion: take it, test for the goal, each open move, the frontier after
    function stages(S) {
      if (!S || !S.seq.length) return [];
      const n = S.seq[S.seq.length - 1], out = ['st_pop', 'st_goal'];
      if (n === g.goal) return out;
      A.slots(g, n).forEach((q, j) => { if (!q.why) out.push('st_nb' + j); });
      out.push('st_after'); return out;
    }
    // the ranked rows the panel shows now: the Detective's cell, the Storyteller's step, the revealed guess
    function curRows() {
      const S = S0(); if (!S) return [];
      if (st.mx === 'detective') return A.rank(S, subject());
      if (st.mx === 'story') return A.rank(S, storyCell());
      if (st.mx === 'guess') return st.gk ? st.gk.rows : [];
      return [];
    }
    // the grid cell a panel box is about (outlined on the grid while the box is hovered or pinned)
    function boxCell(id) {
      const S = S0(); if (!S || !id || st.mode !== 'path') return -1; let m;
      if ((m = /^fr(\d)$/.exec(id))) { const r = curRows()[+m[1]]; return r ? r.s : -1; }
      if ((m = /^ch(\d+)$/.exec(id))) { const c = A.chain(S, chainCell())[+m[1]]; return c == null ? -1 : c; }
      if ((m = /^st_nb(\d)$/.exec(id))) { const n = storyCell(); return n >= 0 ? A.slots(g, n)[+m[1]].s : -1; }
      if (id === 'st_pop') return storyCell();
      return -1;
    }
    const hTex = (s, hk) => {
      const dx = Math.abs(s % g.W - g.goal % g.W), dy = Math.abs(Math.floor(s / g.W) - Math.floor(g.goal / g.W)), v = A.HEUR[hk].f(dx, dy);
      const b = hk === 'manhattan' ? `${dx}+${dy}` : hk === 'euclid' ? `\\sqrt{${dx}^2+${dy}^2}` : hk === 'chebyshev' ? `\\max(${dx},${dy})` : hk === 'octile' ? `\\max(${dx},${dy})+(\\sqrt2-1)\\min(${dx},${dy})` : null;
      return (b ? b + '=' : '') + T.n(v, 2);
    };
    const rowKey = (S, q) => (S.algo === 'astar' ? `f = ${F(q.g, 1)} + ${F(q.wh, 1)} = ${F(q.key, 2)}` : S.algo === 'ucs' ? `g = ${F(q.g, 2)}` : S.algo === 'greedy' ? `h = ${F(q.h, 2)}` : S.algo === 'bfs' ? `entry ${q.o}, ${q.depth} moves` : S.algo === 'dfs' ? `entry ${q.o}` : `${q.g} moves from its end`);

    function renderPanel() {
      if (!panel || !mixOn() || st.mode !== 'path' || !runs.length) return;
      const S = S0();
      let h = `<p class="pg-note" style="margin:0 0 .5em">${MIXES.find(x => x[0] === st.mx)[2]}.</p>`;
      if (S.err) h += `<p class="pg-note">${esc(S.err)}</p>`;
      else if (st.mx === 'detective') h += detPanel(S);
      else if (st.mx === 'story') h += storyPanel(S);
      else if (st.mx === 'showdown') h += showPanel();
      else if (st.mx === 'guess') h += guessPanel(S);
      panel.innerHTML = h;
    }

    /* Detective: the frontier ranked when the cell was taken, its path back to the start, and how its cost adds up */
    function detPanel(S) {
      const subj = subject(), inf0 = subj >= 0 ? S.info[subj] : null, c = chainCell();
      return hd(`${inf0 ? `Why ${xy(subj)} was expanded #${inf0.order + 1}` : 'Next: the frontier now'} · <b>${esc(A.ALGOS[S.algo])}</b>`, 'click any box')
        + rankSvg(S, A.rank(S, subj), inf0 ? inf0.cells : S.inFrontier().size, !!inf0)
        + hd(`The path back to the start · <b>${xy(c)}</b>`, 'parent pointers') + chainSvg(S, c)
        + hd(`How the cost of <b>${xy(c)}</b> adds up`) + sumSvg(S, c);
    }
    // six rows, always (empty ones dashed), so the panel keeps its height from step to step
    function rankSvg(S, rows, size, taken) {
      const D = PG.dg({ sel: selBox() }), al = S.algo, w = S.w, kn = KEYN(al), N = 6, top = 24, rh = 31, hx = [34, 140, 280, 420, 536];
      const heads = al === 'astar' ? ['cell', 'g · cost so far', w > 1 ? `${F(w, 1)} × h · estimate` : 'h · estimate to go', `f = g + ${w > 1 ? F(w, 1) + '·' : ''}h`, 'g then h']
        : al === 'ucs' ? ['cell', 'g · cost so far', 'h · not used', 'f = g', 'g'] : al === 'greedy' ? ['cell', 'g · not used', 'h · estimate to go', 'f = h', 'h']
          : [al === 'bfs' ? 'cell' : 'cell', al === 'bfs' ? 'joined the queue' : 'pushed on the stack', 'moves from S', taken ? 'taken' : 'next', ''];
      let b = heads.map((t, i) => D.lab(hx[i] + 2, 14, t, 's', 'start')).join('');
      const maxK = kn ? Math.max(1e-9, ...rows.map(r => r.key)) : 1;
      for (let i = 0; i < N; i++) {
        const y = top + i * rh, r = rows[i], id = 'fr' + i, lit = i === 0 ? 'lit' : '';
        if (!r) { b += `<rect class="se-empty" x="34" y="${y}" width="600" height="26" rx="6"/>`; continue; }
        b += D.lab(17, y + 17, i === 0 ? '1 ★' : String(i + 1), '', 'middle', i === 0 ? 'purple' : null);
        b += D.node(id, 34, y, 96, 26, 'blue', xy(r.s), null, lit);
        if (!kn) {
          b += D.node(id, 140, y, 120, 26, 'slate', `entry #${r.o}`, null, lit);
          b += D.node(id, 280, y, 120, 26, 'teal', `${r.depth} move${r.depth === 1 ? '' : 's'}`, null, lit);
          b += D.node(id, 420, y, 104, 26, i === 0 ? 'purple' : 'slate', i === 0 ? (al === 'bfs' ? 'the oldest' : 'the newest') : `#${i + 1} in line`, null, lit);
          continue;
        }
        const gUsed = al !== 'greedy', hUsed = al !== 'ucs';
        b += D.node(id, 140, y, 120, 26, gUsed ? 'teal' : 'slate', `g = ${F(r.g, 2)}`, null, lit + (gUsed ? '' : ' se-off'));
        if (al !== 'greedy') b += D.lab(270, y + 17, '+');
        b += D.node(id, 280, y, 120, 26, hUsed ? 'gold' : 'slate', al === 'astar' && w > 1 ? `${F(w, 1)}×${F(r.h, 1)} = ${F(r.wh, 2)}` : `h = ${F(r.h, 2)}`, null, lit + (hUsed ? '' : ' se-off'));
        b += D.lab(410, y + 17, '=');
        b += D.node(id, 420, y, 104, 26, 'purple', `${kn} = ${F(r.key, 2)}`, null, lit);
        // the priority as a bar: g (teal) then w·h (gold), on one scale for the six rows
        const sc = 94 / maxK, gw = al === 'greedy' ? 0 : Math.min(94, r.g * sc), hw = al === 'ucs' ? 0 : Math.min(94 - gw, r.wh * sc);
        b += `<rect class="se-track" x="536" y="${y + 6}" width="96" height="14" rx="2"/>`;
        if (gw > 0.2) b += `<rect class="se-seg" x="537" y="${y + 7}" width="${gw.toFixed(1)}" height="12" style="fill:var(--p-teal)"/>`;
        if (hw > 0.2) b += `<rect class="se-seg" x="${(537 + gw).toFixed(1)}" y="${y + 7}" width="${hw.toFixed(1)}" height="12" style="fill:var(--p-gold)"/>`;
      }
      const yF = top + N * rh + 10;
      b += D.lab(34, yF, `Frontier: ${size} cell${size === 1 ? '' : 's'}${size > N ? ` (best ${N} shown)` : ''}. ${kn ? 'Ties: the smaller h first, then the older entry.' : al === 'bfs' ? 'First in, first out.' : 'Last in, first out.'}`, 's', 'start');
      return D.svg(yF + 6, b, 'The frontier ranked the way the search takes it');
    }
    // the parent chain from the start, at most seven boxes: the start, a gap, and the last five
    function chainSvg(S, c) {
      const D = PG.dg({ sel: selBox() }), K = 7, cw = 634 / K, bw = cw - 20, y = 22, H = 64;
      const ch = A.chain(S, c);
      if (ch[0] !== g.start || !isFinite(S.G[c])) return D.svg(H, D.lab(320, 38, 'Depth-first search sets a cell\'s parent only when it expands the cell.', 's'), 'The path back to the start');
      const P = A.costParts(g, ch), idx = ch.map((_, i) => i), items = ch.length <= K ? idx : [0, -1].concat(idx.slice(ch.length - (K - 2)));
      let b = '';
      items.forEach((i, j) => {
        const x = 6 + j * cw;
        if (j > 0) { b += D.edge(x - 20, y + 18, x, y + 18, false); if (i > 0) { const t = P.steps[i - 1]; b += D.lab(x - 10, y - 5, '+' + F(t.c, t.diag ? 2 : 0), 's'); } }
        if (i < 0) { b += D.node('chgap', x, y, bw, 36, 'slate', '…', `${ch.length - K + 1} more`); return; }
        const s = ch[i], col = i === 0 ? 'green' : i === ch.length - 1 ? 'purple' : g.cost[s] === 5 ? 'gold' : g.cost[s] === 10 ? 'blue' : 'slate';
        b += D.node('ch' + i, x, y, bw, 36, col, xy(s), `g = ${F(i ? P.steps[i - 1].cum : 0, 1)}`);
      });
      return D.svg(H, b, 'The path back to the start, with the cost of each move');
    }
    // g as the sum of its moves (grouped by the ground entered), and the priority f = g + w·h
    function sumSvg(S, c) {
      const D = PG.dg({ sel: selBox() }), al = S.algo, kn = KEYN(al), H = 84, x0 = 96, W = 536;
      const ch = A.chain(S, c);
      if (ch[0] !== g.start || !isFinite(S.G[c])) return D.svg(H, '', 'How the cost adds up');
      const P = A.costParts(g, ch), gT = P.total, h = S.H(c), wh = S.w * h, key = kn ? S.pri(gT, c) : null, sc = W / Math.max(1e-9, gT, key || 0);
      let b = D.lab(4, 27, `g = ${F(gT, 2)}`, '', 'start') + `<rect class="se-track" x="${x0}" y="10" width="${W}" height="26" rx="4"/>`, x = x0;
      P.groups.forEach((q, k) => { const wq = q.total * sc; if (wq <= 0) return; b += D.node('bar' + k, x, 10, wq, 26, q.cost === 5 ? 'gold' : q.cost === 10 ? 'blue' : 'teal', wq > 80 ? `${q.n} × ${F(q.unit, q.diag ? 2 : 0)}` : ''); x += wq; });
      if (!P.groups.length) b += D.lab(x0 + 10, 27, 'The start: nothing paid yet, g = 0.', 's', 'start');
      if (key == null) b += D.lab(4, 67, al === 'bfs' ? 'Breadth-first search does not rank by cost: it takes the oldest cell in its queue.' : 'Depth-first search does not rank by cost: it takes the newest cell on its stack.', 's', 'start');
      else {
        b += D.lab(4, 67, `${kn} = ${F(key, 2)}`, '', 'start') + `<rect class="se-track" x="${x0}" y="50" width="${W}" height="26" rx="4"/>`;
        const gw = al === 'greedy' ? 0 : gT * sc, hw = al === 'ucs' ? 0 : wh * sc;
        if (gw > 0) b += D.node('barg', x0, 50, gw, 26, 'teal', gw > 64 ? `g ${F(gT, 1)}` : '');
        if (hw > 0) b += D.node('barh', x0 + gw, 50, hw, 26, 'gold', hw > 72 ? `${S.w > 1 ? F(S.w, 1) + '·' : ''}h ${F(wh, 1)}` : '');
      }
      return D.svg(H, b, 'How the cost adds up');
    }

    /* Storyteller: one expansion, step by step (the loop as boxes; one box per move, always 4 or 8) */
    function storyPanel(S) {
      const sg = stages(S), end = S.done && st.ss >= sg.length - 1;
      return `<div class="se-bar"><button type="button" class="btn primary" data-act="play">${storyT ? 'Pause' : 'Replay'}</button><button type="button" class="btn" data-act="back">‹ Step</button><button type="button" class="btn" data-act="fwd">Step ›</button><button type="button" class="btn" data-act="next" title="Finish this expansion and show the next one whole">Next cell ››</button><button type="button" class="btn" data-act="reset">Reset</button><span>${S.seq.length ? `expansion ${S.seq.length} · step ${st.ss + 1} of ${sg.length}` : 'not started'}${S.done ? (S.found ? ' · goal reached' : ' · no path') : ''}</span></div>`
        + hd(`One expansion · <b>${esc(A.ALGOS[S.algo])}</b>`, 'click any box') + storySvg(S, sg);
    }
    function actText(rl, al, inf0) {
      if (rl.act === 'closed') return 'explored: skip';
      if (al === 'bfs') return rl.act === 'seen' ? 'queued: skip' : `add · ${inf0.depth + 1} moves`;
      if (al === 'dfs') return rl.act === 'again' ? 'push again (on top)' : 'push on the stack';
      if (rl.act === 'push') return `new: g = ${F(rl.ng, 1)}`;
      if (rl.act === 'better') return `${F(rl.ng, 1)} < ${F(rl.old, 1)}: update`;
      return `${F(rl.ng, 1)} ≥ ${F(rl.old, 1)}: keep`;
    }
    function storySvg(S, sg) {
      const n = S.seq.length ? S.seq[S.seq.length - 1] : -1, inf0 = n >= 0 ? S.info[n] : null, al = S.algo, cnt = g.diag ? 8 : 4;
      const dim = new Set(sg.filter((x, i) => i > st.ss)); if (!inf0) ['st_pop', 'st_goal', 'st_closed', 'st_after'].forEach(x => dim.add(x));
      const D = PG.dg({ sel: selBox(), dim }), sz = inf0 ? inf0.cells : S.inFrontier().size;
      const pr = !inf0 ? 'press Step ›' : al === 'astar' ? `f = ${F(inf0.g, 1)} + ${F(S.w * inf0.h, 1)} = ${F(inf0.pri, 1)}` : al === 'ucs' ? `g = ${F(inf0.g, 2)}` : al === 'greedy' ? `h = ${F(inf0.h, 2)}` : al === 'bfs' ? 'the oldest in the queue' : 'the newest on the stack';
      let b = D.node('st_front', 6, 6, 140, 44, 'gold', 'Frontier', `${sz} cell${sz === 1 ? '' : 's'}`)
        + D.edge(146, 28, 166, 28, sg[st.ss] === 'st_pop') + D.node('st_pop', 166, 6, 190, 44, 'purple', n >= 0 ? `Take ${xy(n)}` : 'Take the best', pr)
        + D.edge(356, 28, 376, 28, sg[st.ss] === 'st_goal') + D.node('st_goal', 376, 6, 116, 44, n >= 0 && n === g.goal ? 'green' : 'rose', 'Goal?', n < 0 ? '–' : n === g.goal ? 'yes: stop' : 'no: go on')
        + D.edge(492, 28, 512, 28, false) + D.node('st_closed', 512, 6, 122, 44, 'teal', 'Explored', `${S.expanded} cell${S.expanded === 1 ? '' : 's'}`);
      b += D.lab(6, 70, al === 'bfs' ? 'Each neighbour not seen before joins the back of the queue' : al === 'dfs' ? 'Each neighbour not expanded yet goes on top of the stack' : 'Each neighbour m: new g = g(n) + the cost of entering m; keep it only if it is cheaper', 's', 'start');
      const sl = n >= 0 ? A.slots(g, n) : null;
      for (let j = 0; j < cnt; j++) {
        const x = 6 + (j % 4) * 158, y = 80 + Math.floor(j / 4) * 62, id = 'st_nb' + j;
        if (!sl) { b += `<rect class="se-empty" x="${x}" y="${y}" width="148" height="54" rx="6"/>`; continue; }
        const q = sl[j], rl = q.why ? null : inf0.relax.find(e => e.s === q.s);
        if (!rl) { b += D.node(id, x, y, 148, 54, 'slate', `${ARROW[j]} ${q.s >= 0 ? xy(q.s) : 'edge'}`, q.why === 'edge' ? 'off the grid' : q.why === 'wall' ? 'a wall' : q.why === 'corner' ? 'cuts a corner: no' : 'not tried: stop', 'se-off'); continue; }
        b += D.node(id, x, y, 148, 54, ACTC[rl.act], `${ARROW[j]} ${xy(q.s)} · ${A.TERRAIN[g.cost[q.s]]}`, actText(rl, al, inf0));
      }
      const yA = 80 + (cnt / 4) * 62 + 4, last = inf0 && n !== g.goal, k = last ? inf0.relax.filter(e => e.act === 'push').length : 0;
      b += D.node('st_after', 6, yA, 300, 44, 'gold', 'Frontier after', last ? `${inf0.cells} − 1 + ${k} new = ${inf0.cellsAfter}` : '–');
      if (last) { const up = inf0.relax.filter(e => e.act === 'better').length, cl = inf0.relax.filter(e => e.act === 'closed').length; b += D.lab(322, yA + 26, `${k} new · ${up} cheaper way${up === 1 ? '' : 's'} in · ${cl} explored already`, 's', 'start'); }
      return D.svg(yA + 50, b, 'One expansion, step by step');
    }
    let storyT = 0;
    function stopStory() { clearInterval(storyT); storyT = 0; }
    function rebuildTo(k) { const r = runs[0]; r.S = A.create(g, r.spec.algo, r.spec); for (let i = 0; i < k && !r.S.done; i++) r.S.step(); }
    function storyFwd() {
      const S = S0(), sg = stages(S);
      if (S.seq.length && st.ss < sg.length - 1) { st.ss++; return true; }
      if (S.done) return false;
      const n0 = S.seq.length; S.step();
      if (S.seq.length > n0) { st.ss = 0; return true; }
      return false;
    }
    function storyBack() {
      const S = S0();
      if (st.ss > 0) { st.ss--; return; }
      if (!S.seq.length) return;
      rebuildTo(S.seq.length - 1);   // stepping back across an expansion replays the search from the start
      st.ss = S0().seq.length ? stages(S0()).length - 1 : -1;
    }
    function storyShow() { const id = stages(S0())[st.ss]; insp.pin(id ? { kind: 'box', id } : null); frame(true); }
    function story(a) {
      const S = S0(); if (!S) return;
      if (a === 'play') {
        if (storyT) { stopStory(); renderPanel(); return; }
        if (S.done && st.ss >= stages(S).length - 1) { rebuildTo(0); st.ss = -1; }
        if (PG.reduced()) { let i = 0; while (storyFwd() && i++ < 1e5); storyShow(); return; }   // reduced motion: jump to the end
        storyT = setInterval(() => {
          if (!panel || !panel.isConnected || !cvs[0] || !cvs[0].c.visible()) { stopStory(); return; }
          if (!storyFwd()) stopStory();
          storyShow();
        }, 900);
        storyFwd(); storyShow(); return;
      }
      stopStory();
      if (a === 'fwd') storyFwd();
      else if (a === 'back') storyBack();
      else if (a === 'next') { if (!S.done) S.step(); st.ss = S0().seq.length ? stages(S0()).length - 1 : -1; }
      else if (a === 'reset') { rebuildTo(0); st.ss = -1; }
      storyShow();
    }

    /* Showdown: two searches, one grid */
    const RULE = r => ({ bfs: 'oldest cell (a queue)', dfs: 'newest cell (a stack)', ucs: 'lowest f = g', greedy: 'lowest f = h', astar: r.spec.w > 1 ? `lowest f = g + ${F(r.spec.w, 1)}·h` : 'lowest f = g + h', bibfs: 'next cell of the smaller layer, from both ends' })[r.key === 'wastar' ? 'astar' : r.key];
    const keyAt = (S, s) => { const i = S.info[s]; if (!i) return ''; return S.algo === 'astar' ? `f = ${F(i.g, 1)} + ${F(S.w * i.h, 1)} = ${F(i.pri, 2)}` : S.algo === 'ucs' ? `g = ${F(i.g, 2)}` : S.algo === 'greedy' ? `h = ${F(i.h, 2)}` : S.algo === 'dfs' ? 'the newest' : S.algo === 'bfs' ? `${i.depth} moves from the start` : `${i.depth} moves from its end`; };
    function showPanel() {
      if (runs.length < 2) return '';
      const [ra, rb] = runs, SA = ra.S, SB = rb.S, cmp = A.compare(SA, SB);
      let t, c = 'slate';
      // short lines: the panel's height must not change while the searches run (the boxes below carry the details)
      if (!SA.expanded && !SB.expanded) t = 'Press Play or “Expand one”: one cell for each search per step.';
      else if (!(SA.done && SB.done)) t = `Expanded so far: A ${SA.expanded}, B ${SB.expanded}.`;
      else {
        const ca = SA.found ? SA.cost : NaN, cb = SB.found ? SB.cost : NaN, same = Math.abs(ca - cb) < 1e-9;
        t = !SA.found && !SB.found ? 'Neither search found a path.' : same ? `Both paths cost ${F(ca, 2)}${isFinite(opt) && Math.abs(ca - opt) < 1e-9 ? ', the cheapest possible' : ''}.` : `A's path costs ${F(ca, 2)}, B's ${F(cb, 2)} (cheapest ${F(opt, 2)}).`;
        c = same ? 'green' : 'purple';
      }
      const sw = (col, a, txt, ln) => `<span><i${ln ? ' class="ln"' : ''} style="--c:${ln ? `var(--p-${col})` : `color-mix(in srgb,var(--p-${col}) ${a}%,var(--surface))`}"></i>${txt}</span>`;
      return `<div class="pg-verdict se-vd" style="--c:var(--p-${c})">${t}</div><div class="se-leg">${sw('teal', 50, 'only A')}${sw('slate', 40, 'both')}${sw('purple', 50, 'only B')}${sw('teal', 0, 'A’s path', 1)}${sw('purple', 0, 'B’s path (dashed)', 1)}</div>`
        + hd(`A · <b>${esc(name(ra))}</b> against B · <b>${esc(name(rb))}</b>`, 'click any box') + showSvg(ra, rb, cmp);
    }
    function showSvg(ra, rb, cmp) {
      const D = PG.dg({ sel: selBox() });
      let b = '';
      [[ra, 'A', 6], [rb, 'B', 326]].forEach(([r, L2, x]) => {
        const S = r.S, ok = S.found && isFinite(opt) ? Math.abs(S.cost - opt) < 1e-9 : null;
        b += D.lab(x + 2, 12, `${L2} · ${SHORT[r.key]}`, 'h', 'start');
        b += D.node('sd_r' + L2, x, 20, 308, 40, L2 === 'A' ? 'teal' : 'purple', 'Takes the ' + RULE(r));
        b += D.node('sd_e' + L2, x, 68, 150, 40, 'slate', `${S.expanded} expanded`, `frontier peak ${S.maxCells} cells`);
        b += D.node('sd_c' + L2, x + 158, 68, 150, 40, ok ? 'green' : ok === false ? 'rose' : 'slate', S.found ? `path cost ${F(S.cost, 2)}` : S.done ? 'no path' : 'searching…', ok == null ? null : ok ? 'optimal' : `${F(S.cost / opt, 2)} × the cheapest`);
      });
      const y0 = 140, x0 = 70, Wb = 562, sc = Wb / Math.max(1, ra.S.expanded, rb.S.expanded);
      b += D.lab(6, y0 - 10, 'Cells expanded: shared, and only this search', 'h', 'start');
      [[ra.S, 'A', 'aOnly', 'teal', y0], [rb.S, 'B', 'bOnly', 'purple', y0 + 34]].forEach(([S, L2, key, col, y]) => {
        b += D.lab(6, y + 17, `${L2} = ${S.expanded}`, '', 'start') + `<rect class="se-track" x="${x0}" y="${y}" width="${Wb}" height="26" rx="4"/>`;
        const wb = cmp.both * sc, wo = cmp[key] * sc;
        if (wb > 0) b += D.node('sd_both', x0, y, wb, 26, 'slate', wb > 76 ? `both ${cmp.both}` : '');
        if (wo > 0) b += D.node('sd_' + key, x0 + wb, y, wo, 26, col, wo > 76 ? `only ${L2} ${cmp[key]}` : '');
      });
      const yS = y0 + 78;
      b += D.node('sd_split', 6, yS, 628, 44, cmp.split >= 0 ? 'gold' : 'slate', cmp.split >= 0 ? `They part ways at expansion #${cmp.split + 1}: A takes ${xy(cmp.a)}, B takes ${xy(cmp.b)}` : 'The same cells in the same order so far', cmp.split >= 0 ? `A: ${keyAt(ra.S, cmp.a)} · B: ${keyAt(rb.S, cmp.b)}` : 'they part ways at the first step their rules disagree');
      return D.svg(yS + 50, b, 'Two searches compared');
    }

    /* Guess first: pick the next cell on the grid; the ranking stays hidden (laid out invisibly) until you do */
    function guessPanel(S) {
      const rev = st.guess !== null, nm = A.ALGOS[S.algo];
      const btn = S.done ? ['gagain', 'Start again'] : rev ? ['gnext', 'Next guess ›'] : ['gshow', 'Show me'];
      const bar = `<div class="se-bar"><button type="button" class="btn${S.done || rev ? ' primary' : ''}" data-act="${btn[0]}">${btn[1]}</button><span>Score: ${st.score[0]} of ${st.score[1]}</span></div>`;
      const ans = (v, rows) => `<div class="pg-verdict se-vd" style="--c:var(--p-${v.c})">${v.t}</div>` + hd(`The frontier, ranked · <b>${esc(nm)}</b>`, rows.length ? 'click any box' : '') + rankSvg(S, rows, v.size, false);
      if (rev) return bar + `<div class="se-gw">${ans(guessVerdict(S), st.gk.rows)}</div>`;
      const card = S.done ? `<p class="pg-gq">The search is finished.</p><p>${S.found ? `It reached the goal: the path costs ${F(S.cost, 2)}.` : 'There is no path to the goal.'} Your score: ${st.score[0]} of ${st.score[1]}. Press “Start again”, or change the maze or the search.</p>`
        : `<p class="pg-gq">Which cell will ${esc(nm)} expand next?</p><p>Click one of the gold frontier cells on the grid (or focus the grid, move with the arrow keys and press Enter).</p><p class="pg-note">${st.gmsg ? esc(st.gmsg) : `${S.inFrontier().size} cells are waiting. ${hint(S)}`}</p>`;
      return bar + `<div class="pg-gwrap se-gw"><div class="pg-ghide" aria-hidden="true" inert>${ans({ c: 'slate', t: '&nbsp;', size: 0 }, [])}</div><div class="pg-guess">${card}</div></div>`;
    }
    function guessVerdict(S) {
      const k = st.gk, pk = k.pk, al = S.algo, kn = KEYN(al), nm = SHORT[al], pr = k.prow, kv = v => `${kn} = ${F(v, 2)}`;
      // t: one short line for the panel (its height stays fixed); long: the full reason, for the Inspector
      if (k.pick < 0) return { c: 'slate', size: pk.size, t: `${nm} expands ${xy(pk.s)} next.`, long: `${nm} expands ${xy(pk.s)}${kn ? `, with the lowest ${kv(pk.key)}` : al === 'bfs' ? ', the oldest cell in the queue' : ', the newest cell on the stack'}.` };
      if (k.pick === pk.s) return { c: 'green', size: pk.size, t: `Right: ${nm} expands ${xy(pk.s)}.`, long: `Right: ${xy(pk.s)} ${kn ? `has the lowest ${kv(pk.key)}` : al === 'bfs' ? 'is the oldest cell in the queue' : 'is on top of the stack'}.` };
      if (k.ok) return { c: 'green', size: pk.size, t: `${kn ? 'Right, a tie' : 'Right layer'}: ${nm} takes ${xy(pk.s)} first.`, long: kn ? `Right, a tie: your ${xy(k.pick)} also has ${kv(pk.key)}. Ties go to the smaller h, then the older entry, so ${xy(pk.s)} goes first.` : `Right layer: your ${xy(k.pick)} is also ${pk.depth} moves from the start. The queue takes ${xy(pk.s)} first because it joined earlier.` };
      return { c: 'rose', size: pk.size, t: `Not this time: ${nm} takes ${xy(pk.s)}.`, long: `Not this time: ${nm} takes ${xy(pk.s)}` + (kn ? ` (${kv(pk.key)}); your ${xy(k.pick)} has ${kv(pr.key)}.` : al === 'bfs' ? `, ${pk.depth} moves from the start; your ${xy(k.pick)} is ${pr.depth} moves away.` : `, the cell pushed last; your ${xy(k.pick)} sits lower in the stack.`) };
    }
    // before each guess: if only one cell is waiting there is nothing to guess, so expand it
    function guessPrep() { const S = S0(); if (!S) return; let i = 0; while (!S.done && S.inFrontier().size < 2 && i++ < 1e5) S.step(); }
    function guessAt(s) {
      const S = S0(); if (!S || S.done || st.guess !== null) return;
      if (s < 0 || !S.inFrontier().has(s)) { st.gmsg = 'Pick one of the gold frontier cells: only they can be expanded next.'; renderPanel(); return; }
      const pk = A.peek(S), all = A.rank(S, -1, Infinity);
      st.gk = { pk, rows: all.slice(0, 6), prow: all.find(r => r.s === s), pick: s, ok: pk.ties.includes(s) };
      st.guess = s; st.gcur = -1; st.score[1]++; if (st.gk.ok) st.score[0]++;
      insp.hover(null); insp.pin(null); frame(true);
    }
    function guessShow() { const S = S0(); if (!S || S.done) return; const pk = A.peek(S); if (!pk) return; st.gk = { pk, rows: A.rank(S, -1), prow: null, pick: -1, ok: false }; st.guess = -1; insp.pin(null); frame(true); }
    function guessNext() { const S = S0(); if (!S) return; if (st.guess !== null && !S.done) S.step(); st.guess = null; st.gk = null; st.gmsg = ''; guessPrep(); insp.pin(null); frame(true); }

    function act(a) {
      if (['play', 'back', 'fwd', 'next', 'reset'].includes(a)) story(a);
      else if (a === 'gshow') guessShow(); else if (a === 'gnext') guessNext(); else if (a === 'gagain') { finishedBefore = false; resetRuns(); }
    }
    function boxClick(id) {
      if (hidden()) return;
      if (st.mx === 'story') { const i = stages(S0()).indexOf(id); if (i >= 0) { stopStory(); st.ss = i; insp.pin({ kind: 'box', id }); frame(true); return; } }
      insp.toggle({ kind: 'box', id });
    }
    function cellClick(o, s) {
      const sel = s >= 0 ? { kind: 'cell', id: o.slot + ':' + s, s, slot: o.slot } : null;
      if (hidden()) { guessAt(s); return; }
      if (st.mx === 'detective' && s >= 0 && S0() && S0().order[s] >= 0) { st.dc = st.dc === s ? -1 : s; insp.pin(null); frame(true); return; }
      insp.toggle(sel); draw();
    }

    /* ---------- the modes' Inspector cards ---------- */
    // one frontier entry: its numbers and why it ranks where it does
    function candCard(rows, i, S, kick) {
      const r = rows[i], C = PG.col();
      if (!r) return { kicker: kick, title: 'An empty slot', body: '<p>The frontier held fewer than six cells.</p>' };
      const al = S.algo, w = S.w, b = rows[0], kn = KEYN(al), hs = h2go ? h2go[r.s] : NaN;
      let why;
      if (i === 0) why = al === 'bfs' ? 'It was the oldest cell in the queue (first in, first out), so the search takes it.' : al === 'dfs' ? 'It was on top of the stack (last in, first out), so the search takes it.' : `It has the lowest ${kn} in the frontier, so the search takes it.`;
      else if (kn) { const d = r.key - b.key; why = Math.abs(d) < 1e-9 ? `It ties with #1 at ${kn} = ${F(r.key, 2)}. The tie goes to the smaller h${Math.abs(r.h - b.h) < 1e-9 ? ' and then, with h equal too, to the entry added first' : ''}, so #1 goes first.` : `Its ${kn} is ${F(d, 2)} higher than the ${kn} of #1, so it waits.`; }
      else why = al === 'bfs' ? `It joined the queue after #1 (entry ${r.o} against ${b.o}), so it waits its turn.` : `It sits lower in the stack than #1, which was pushed later (entry ${b.o} against ${r.o}).`;
      const tex = al === 'astar' ? [`f=g+${w > 1 ? T.n(w, 1) + '\\,' : ''}h=${T.n(r.g, 2)}+${w > 1 ? T.n(w, 1) + '\\times ' : ''}${T.n(r.h, 2)}=${T.n(r.key, 2)}`, `h=${hTex(r.s, S.hk)}`] : al === 'ucs' ? `f=g=${T.n(r.g, 2)}` : al === 'greedy' ? `f=h=${hTex(r.s, S.hk)}` : null;
      const rw = [];
      if (!kn) rw.push(['moves from the start', String(r.depth)], ['entry number (order added)', String(r.o)]);
      rw.push(['g: cost of the path to here', F(r.g, 2) + (kn && al !== 'greedy' ? '' : ' (not used to rank)')]);
      if (al === 'greedy' || al === 'astar') rw.push([`h: ${HN[S.hk]} estimate to the goal`, F(r.h, 2)], ['h*: the true cheapest cost to the goal', isFinite(hs) ? F(hs, 2) : 'unreachable']);
      return { kicker: kick, title: `#${i + 1} ${xy(r.s)}${i === 0 ? ' ★' : ''}`, color: i === 0 ? C.purple : C.gold, body: `<div class="se-why"><b>${i === 0 ? 'Why first?' : 'Why not first?'}</b> ${why}</div>`, tex, rows: rw };
    }
    function chainCard(id) {
      const S = S0(), ch = A.chain(S, chainCell());
      if (id === 'chgap') return { kicker: 'The path back to the start', title: `${ch.length - 6} cells not shown`, body: '<p>The chain is long, so the panel shows the start and the last five cells. The dashed purple line on the grid traces the whole path.</p>' };
      const i = +id.slice(2), P = A.costParts(g, ch);
      if (i === 0) return { kicker: 'The path back to the start', title: `${xy(ch[0])}: the start`, body: '<p>Every path begins here, with nothing paid yet.</p>', tex: 'g(S)=0' };
      const t = P.steps[i - 1]; if (!t) return null;
      return { kicker: `The path back to the start · move ${i} of ${ch.length - 1}`, title: `${xy(t.a)} → ${xy(t.b)}`,
        body: `<p>Entering ${A.TERRAIN[t.cost]} ground costs ${t.cost}${t.diag ? ', times √2 because the move is diagonal' : ''}. The cost so far g grows by that much at each move.${KEYN(S.algo) && S.algo !== 'greedy' ? '' : ' (This search does not rank by g; it is shown for comparison.)'}</p><p>${xy(t.a)} is the parent of ${xy(t.b)}: the search reached ${xy(t.b)} from it${S.algo === 'ucs' || S.algo === 'astar' ? ', along the cheapest way it had found' : ''}.</p>`,
        tex: [`c=${t.cost}${t.diag ? '\\times\\sqrt2' : ''}=${T.n(t.c, 2)}`, `g=${T.n(t.cum - t.c, 2)}+${T.n(t.c, 2)}=${T.n(t.cum, 2)}`] };
    }
    function barCard(id) {
      const S = S0(), c = chainCell(), P = A.costParts(g, A.chain(S, c)), al = S.algo, gT = P.total, h = S.H(c), wh = S.w * h, hs = h2go ? h2go[c] : NaN;
      if (/^bar\d+$/.test(id)) { const q = P.groups[+id.slice(3)]; if (!q) return null; return { kicker: 'How the cost adds up', title: `${q.n} move${q.n === 1 ? '' : 's'} into ${q.terrain}${q.diag ? ', diagonal' : ''}`, body: `<p>Each such move costs ${q.cost}${q.diag ? ' × √2' : ''} = ${F(q.unit, 2)}.</p>`, tex: `${q.n}\\times ${T.n(q.unit, 2)}=${T.n(q.total, 2)}` }; }
      if (id === 'barg') return { kicker: 'How the cost adds up', title: `g = ${F(gT, 2)}`, body: '<p>The cost so far adds up the moves on the path back to the start, grouped by the ground they enter.</p>', tex: `g=${P.groups.map(q => `${q.n}\\times ${T.n(q.unit, 2)}`).join('+') || '0'}=${T.n(gT, 2)}` };
      if (id === 'barh') return { kicker: 'How the cost adds up', title: `${S.w > 1 ? F(S.w, 1) + ' · ' : ''}h = ${F(wh, 2)}`, body: `<p>The ${HN[S.hk]} heuristic counts the remaining steps as open ground (cost 1) and ignores walls, mud and water. The true cheapest cost to the goal from here is h* = ${isFinite(hs) ? F(hs, 2) : '∞'}${isFinite(hs) ? `, so h ${h <= hs + 1e-9 ? 'does not overestimate here' : 'overestimates here'}` : ''}.${S.w > 1 ? ` Weighted A* multiplies h by w = ${F(S.w, 1)}: it trusts the estimate more and searches less, at the price of a path up to w times the cheapest.` : ''}</p>`, tex: [`h=${hTex(c, S.hk)}`].concat(al === 'astar' ? [`f=g+${S.w > 1 ? T.n(S.w, 1) + '\\,' : ''}h=${T.n(gT, 2)}+${T.n(wh, 2)}=${T.n(gT + wh, 2)}`] : []) };
      return null;
    }
    const FRONTNOW = S => FRONT[S.algo] || '';
    function storyCard(id) {
      const S = S0(), n = S.seq.length ? S.seq[S.seq.length - 1] : -1, inf0 = n >= 0 ? S.info[n] : null, al = S.algo, sg = stages(S), i = sg.indexOf(id);
      const kick = (i >= 0 ? `Step ${i + 1} of ${sg.length} · ` : '') + `expansion ${S.seq.length}`;
      if (id === 'st_front') return { kicker: kick, title: `The frontier: ${inf0 ? inf0.cells : S.inFrontier().size} cells waiting`, body: `<p>${FRONTNOW(S)} The frontier holds every cell the search has reached but not expanded yet (gold squares on the grid).</p>` };
      if (!inf0) return { kicker: 'Storyteller', title: 'Not started', body: '<p>Press Step › to take the first cell, the start, out of the frontier.</p>' };
      if (id === 'st_pop') return candCard(A.rank(S, n), 0, S, kick + ' · take the best');
      if (id === 'st_goal') return { kicker: kick + ' · the goal test', title: n === g.goal ? 'Yes: the goal. Stop.' : `No: ${xy(n)} is not the goal`, body: n === g.goal ? `<p>The search stops when it takes the goal out of the frontier${S.found ? `; following the parents back gives a path of cost ${F(S.cost, 2)}` : ''}.${al === 'ucs' || al === 'astar' ? ' It tests a cell when it takes it, not when it first sees it: a cheaper way to the goal could still have been waiting in the frontier.' : ''}</p>` : '<p>Not the goal, so the search keeps going: next it tries each move out of this cell.</p>' };
      if (id === 'st_closed') return { kicker: kick, title: `${S.expanded} cell${S.expanded === 1 ? '' : 's'} explored`, body: '<p>An explored cell is finished: this graph search never expands it again. On the grid, explored cells are shaded from teal (early) to purple (late).</p>' };
      if (id === 'st_after') {
        if (n === g.goal) return { kicker: kick, title: 'Stopped at the goal', body: '<p>The goal was taken, so the frontier no longer matters.</p>' };
        const k = inf0.relax.filter(e => e.act === 'push').length, up = inf0.relax.filter(e => e.act === 'better').length;
        return { kicker: kick + ' · the frontier after', title: `${inf0.cellsAfter} cells waiting`, body: `<p>The cell just taken leaves the frontier and the ${k} newly reached neighbour${k === 1 ? '' : 's'} join it.${up ? ` ${up} cell${up === 1 ? '' : 's'} already waiting got a cheaper g and stay${up === 1 ? 's' : ''} in the frontier with the better value.` : ''}${al === 'dfs' ? ' A cell pushed again is already waiting, so it counts once.' : ''}</p>`, tex: `${inf0.cells}-1+${k}=${inf0.cellsAfter}` };
      }
      const m = /^st_nb(\d)$/.exec(id);
      return m ? nbCard(S, n, inf0, +m[1], kick) : null;
    }
    function nbCard(S, n, inf0, j, kick) {
      const q = A.slots(g, n)[j], al = S.algo, dir = ARROW[j];
      if (!q) return null;
      if (q.why) return { kicker: kick, title: `${dir} ${q.s >= 0 ? xy(q.s) : 'off the grid'}: no move`, body: `<p>${q.why === 'edge' ? 'The grid ends here.' : q.why === 'wall' ? 'A wall: no search can enter it.' : 'A diagonal move may not cut past the corner of a wall.'}</p>` };
      const rl = inf0.relax.find(e => e.s === q.s);
      if (!rl) return { kicker: kick, title: `${dir} ${xy(q.s)}: not tried`, body: '<p>The search stopped at the goal, so it never tries the moves out of it.</p>' };
      const tex = [`c=${g.cost[q.s]}${q.d ? '\\times\\sqrt2' : ''}=${T.n(q.c, 2)}`, `g(n)+c=${T.n(inf0.g, 2)}+${T.n(q.c, 2)}=${T.n(rl.ng, 2)}`];
      let title, body;
      if (rl.act === 'closed') { title = 'Already explored: skip'; body = 'This cell was expanded earlier, and graph search never expands a cell twice.'; }
      else if (al === 'bfs') { title = rl.act === 'seen' ? 'Already in the queue: skip' : 'New: join the back of the queue'; body = rl.act === 'seen' ? 'Breadth-first search already queued this cell from an earlier cell. The first time is enough, because it counts moves, not costs.' : `It is ${inf0.depth + 1} moves from the start, and it waits behind every cell queued before it.`; }
      else if (al === 'dfs') { title = rl.act === 'again' ? 'Pushed again, on top' : 'New: push on the stack'; body = rl.act === 'again' ? 'It is already on the stack from another cell. This newer copy goes on top and will be taken first; the old copy is skipped later.' : 'It goes on top of the stack, so depth-first search dives into it soon.'; }
      else if (rl.act === 'push') { title = `New: g = ${F(rl.ng, 2)}, join the frontier`; body = `This is the first way the search has found into this cell. It joins the frontier, with ${xy(n)} as its parent.` + (al === 'astar' ? ` Its f = g + ${S.w > 1 ? F(S.w, 1) + '·' : ''}h = ${F(rl.ng, 2)} + ${F(S.w * S.H(q.s), 2)} = ${F(S.pri(rl.ng, q.s), 2)}.` : al === 'greedy' ? ` Its h = ${F(S.H(q.s), 2)} decides its place.` : ''); }
      else if (rl.act === 'better') { title = `Cheaper: ${F(rl.ng, 2)} < ${F(rl.old, 2)}, update`; body = `The search had reached this cell before at cost ${F(rl.old, 2)}. Through ${xy(n)} it costs less, so g and the parent change and the cell moves up in the frontier.`; tex.push(`${T.n(rl.ng, 2)}<${T.n(rl.old, 2)}`); }
      else { title = `Not cheaper: ${F(rl.ng, 2)} ≥ ${F(rl.old, 2)}, keep`; body = `The search already has a way into this cell that costs ${F(rl.old, 2)}. Going through ${xy(n)} is not cheaper, so nothing changes.`; tex.push(`${T.n(rl.ng, 2)}\\ge ${T.n(rl.old, 2)}`); }
      return { kicker: `${kick} · ${dir} ${xy(q.s)}`, title, body: `<p>${body}</p>`, tex: KEYN(al) ? tex : null, rows: [['ground', A.TERRAIN[g.cost[q.s]]], ['move', q.d ? 'diagonal' : 'straight'], ['cost of entering, c', F(q.c, 2)]] };
    }
    function showCard(id) {
      const [ra, rb] = runs; if (!rb) return null;
      const cmp = A.compare(ra.S, rb.S), r = id.endsWith('A') ? ra : rb, L2 = r === ra ? 'A' : 'B';
      if (id === 'sd_rA' || id === 'sd_rB') { const k = r.key === 'wastar' ? 'astar' : r.key; return { kicker: `Search ${L2}`, title: name(r), body: IDLE[k][0], tex: k === 'astar' ? (r.spec.w > 1 ? `f(n)=g(n)+${T.n(r.spec.w, 1)}\\,h(n)` : 'f(n)=g(n)+h(n)') : IDLE[k][1] }; }
      if (id === 'sd_eA' || id === 'sd_eB') return { kicker: `Search ${L2}`, title: `${r.S.expanded} cells expanded`, body: '<p>Each expansion takes one cell out of the frontier and tries the moves out of it. Fewer expansions means less work for the same question.</p>', rows: [['cells expanded', String(r.S.expanded)], ['most cells in the frontier at once', String(r.S.maxCells)]] };
      if (id === 'sd_cA' || id === 'sd_cB') {
        const S = r.S, ok = S.found && isFinite(opt);
        return { kicker: `Search ${L2}`, title: S.found ? `Path cost ${F(S.cost, 2)}` : S.done ? 'No path' : 'Still searching', body: ok ? `<p>The cheapest possible path costs ${F(opt, 2)} (uniform-cost search finds it), so this one is ${Math.abs(S.cost - opt) < 1e-9 ? '<span class="se-yes">optimal</span>' : `<span class="se-no">${F(S.cost / opt, 3)} times the cheapest</span>`}.${r.key === 'wastar' ? ` Weighted A* promises at most w = ${F(r.spec.w, 1)} times the cheapest when h is admissible.` : ''}</p>` : '<p>Run the search to the end to see its path.</p>', tex: ok ? `\\frac{\\text{cost}}{\\text{cheapest}}=\\frac{${T.n(S.cost, 2)}}{${T.n(opt, 2)}}=${T.n(S.cost / opt, 3)}` : null, rows: S.found ? [['moves on the path', String(S.path.length - 1)], ['cost', F(S.cost, 2)]] : null };
      }
      if (id === 'sd_both' || id === 'sd_aOnly' || id === 'sd_bOnly') return { kicker: 'Showdown · the bars add up', title: id === 'sd_both' ? `${cmp.both} cells expanded by both` : id === 'sd_aOnly' ? `${cmp.aOnly} cells only A expanded` : `${cmp.bOnly} cells only B expanded`, body: '<p>Each bar is one search\'s expanded cells: the ones both searches expanded (grey on the grid), then the ones only this search did (teal for A, purple for B).</p>', tex: [`\\lvert A\\rvert=${cmp.both}+${cmp.aOnly}=${ra.S.expanded}`, `\\lvert B\\rvert=${cmp.both}+${cmp.bOnly}=${rb.S.expanded}`] };
      if (id === 'sd_split') {
        if (cmp.split < 0) return { kicker: 'Showdown', title: 'No difference yet', body: '<p>So far both searches took the same cells in the same order. They part ways at the first step where their rules rank the frontier differently.</p>' };
        const top3 = (rr, s, L3) => A.rank(rr.S, s).slice(0, 3).map((q, i) => [`${L3} #${i + 1} ${xy(q.s)}`, rowKey(rr.S, q)]);
        return { kicker: 'Showdown · where they part ways', title: `Expansion #${cmp.split + 1}: A takes ${xy(cmp.a)}, B takes ${xy(cmp.b)}`, body: '<p>Up to here both searches expanded the same cells in the same order. At this step each ranks its frontier by its own rule, and the rules disagree. The best three in each frontier at that moment:</p>', rows: top3(ra, cmp.a, 'A').concat([['', '']], top3(rb, cmp.b, 'B')) };
      }
      return null;
    }
    function boxCard(id) {
      const S = S0(); if (!S) return null;
      if (id.startsWith('sd_')) return showCard(id);
      if (id.startsWith('st_')) return storyCard(id);
      if (/^fr\d$/.test(id)) return candCard(curRows(), +id.slice(2), S, st.mx === 'guess' ? 'Guess first · the ranking' : st.mx === 'story' ? 'Take the best' : `Detective · the frontier when ${subject() >= 0 ? xy(subject()) + ' was taken' : 'the search starts'}`);
      if (/^ch/.test(id)) return chainCard(id);
      if (/^bar/.test(id)) return barCard(id);
      return null;
    }
    // a mode's card when no box is chosen
    function modeIdle() {
      const S = S0(); if (!S) return { title: 'Loading' };
      if (st.mx === 'showdown') {
        const [a, b] = runs; if (!b) return { title: 'Loading' }; const cmp = A.compare(a.S, b.S);
        return { kicker: 'Showdown', title: `${SHORT[a.key]} against ${SHORT[b.key]}`, body: '<p>Both searches run on the same maze, one expansion each per step. On the grid, teal cells were expanded only by A, purple only by B, grey by both. The rings A and B mark the first step at which they chose differently: from there each follows its own rule.</p>', rows: [[name(a), `${a.S.expanded} expanded${a.S.found ? `, cost ${F(a.S.cost, 2)}` : ''}`], [name(b), `${b.S.expanded} expanded${b.S.found ? `, cost ${F(b.S.cost, 2)}` : ''}`], ['expanded by both', String(cmp.both)], ['only A · only B', `${cmp.aOnly} · ${cmp.bOnly}`]], foot: 'Click a box in the panel for its math, or a cell on the grid for its numbers in both searches.' };
      }
      if (S.err) return { kicker: 'Place a start and a goal', title: 'Nothing to search', body: `<p>${esc(S.err)}</p>` };
      if (st.mx === 'guess') {
        if (S.done && !st.gk) return { kicker: 'Guess first', title: 'The search is finished', body: `<p>${S.found ? `It reached the goal with ${S.expanded} expansions; the path costs ${F(S.cost, 2)}.` : 'There is no path to the goal.'} The numbers are no longer secret: click any explored cell on the grid to see its g, h and the frontier it was taken from.</p>`, rows: [['your score', `${st.score[0]} of ${st.score[1]}`]], foot: 'Press “Start again” to play this maze once more.' };
        if (hidden()) return { kicker: 'Guess first', title: 'Make your guess', body: `<p>The Inspector stays closed until you guess, because a cell's numbers would give the answer away. ${hint(S)}</p><p>Work it out from the grid: count the moves back to S (that is g on open ground) and the moves left to G (h).</p>`, foot: 'Click a gold frontier cell on the grid. “Show me” reveals the answer without scoring.' };
        const v = guessVerdict(S);
        return { kicker: 'Guess first', title: v.c === 'green' ? 'Right' : v.c === 'rose' ? 'Not this time' : 'The answer', color: `var(--p-${v.c})`, body: `<p>${v.long}</p><p>The panel ranks the whole frontier the way the search does; the dots on the grid show the same order. Click a row for its numbers.</p>`, rows: [['your score', `${st.score[0]} of ${st.score[1]}`]], foot: 'Press “Next guess” to let the search take its cell and guess again.' };
      }
      if (st.mx === 'story') return { kicker: 'Storyteller · ' + A.ALGOS[S.algo], title: 'One expansion at a time', body: '<p>Every search here repeats one loop: take the best cell out of the frontier, stop if it is the goal, otherwise try each move out of it and put the newly reached cells in the frontier. Step › walks through the loop one box at a time; the box being explained is outlined in the panel and on the grid.</p>', tex: IDLE[S.algo][1], foot: '‹ Step goes back, even across expansions. “Next cell” jumps to the next expansion.' };
      const subj = subject();
      const c = subj >= 0 ? candCard(A.rank(S, subj), 0, S, `Detective · ${A.ALGOS[S.algo]}`) : { kicker: `Detective · ${A.ALGOS[S.algo]}`, title: 'Nothing expanded yet', body: `<p>${IDLE[S.algo][0].replace(/<\/?p>/g, '')}</p><p>Press “Expand one” or Play in the rail. The panel then explains each cell the search takes.</p>`, tex: IDLE[S.algo][1] };
      c.foot = 'Click any box in the panel for its numbers. Click an explored cell on the grid to ask about that cell instead; click it again to follow the newest expansion.';
      return c;
    }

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
        if (st.mode === 'path' && mixOn()) return g && runs.length ? modeIdle() : { title: 'Loading' };
        if (st.mode === 'path' || !T0) return g ? pathIdle() : { title: 'Loading' };
        const ab = st.gm === 'ab';
        return { kicker: ab ? 'Alpha-beta pruning' : 'Minimax', title: ab ? 'Same answer, fewer leaves' : 'Assume both players play perfectly', body: ab ? '<p>Alpha-beta search returns exactly the minimax value but skips branches that cannot change the decision. α is the value MAX can already guarantee somewhere on the path from the root, β the value MIN can guarantee. When a node\'s value crosses that window (α ≥ β), its remaining children are pruned (greyed, red cut mark). Good move ordering prunes more: with the best child first it evaluates about b^(d/2) leaves instead of b^d.</p>' : '<p>Minimax searches the whole tree. MAX (triangles pointing up) picks the child with the largest value, MIN (pointing down) the smallest, from the leaves up to the root. It evaluates every leaf.</p>', tex: ab ? ['\\text{MAX: } v=\\max(v,\\text{child}),\\ \\alpha=\\max(\\alpha,v),\\ \\text{stop if } v\\ge\\beta', '\\text{MIN: } v=\\min(v,\\text{child}),\\ \\beta=\\min(\\beta,v),\\ \\text{stop if } v\\le\\alpha'] : 'V(n)=\\begin{cases}\\text{value}(n)&n\\text{ a leaf}\\\\ \\max_c V(c)& n\\text{ MAX}\\\\ \\min_c V(c)& n\\text{ MIN}\\end{cases}', rows: [['leaves', String(T0.leaves.length)], ['evaluated by this search', String(AB.visitedLeaves.length)], ['root value', String(AB.value)]], foot: 'Step with Next event (or the left and right arrow keys on the tree). Click any node to see its value, α and β at this step, and why a branch was pruned.' };
      },
      explain: sel => {
        const C = PG.col();
        if (sel.kind === 'node') return st.mode === 'game' ? nodeCard(sel.id, C) : null;
        if (sel.kind === 'box') return st.mode === 'path' && mixOn() && !hidden() ? boxCard(sel.id) || modeIdle() : null;
        if (sel.kind === 'cell') { if (hidden()) return modeIdle(); return st.mode === 'path' && g && sel.s < g.W * g.H ? cellCard(sel, C) : null; }
        return null;
      },
      onPin: () => { if (st.mode === 'game' && T0) syncLeaf(); draw(); renderPanel(); }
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
        if (mixOn()) { o.mx = st.mx; if (st.race) o.algo = st.algo; if (st.mx === 'showdown') { o.sa = st.sa; o.sb = st.sb; } }
      } else Object.assign(o, { tr: st.tree, gm: st.gm, ord: st.ord, lv: (st.leaves || []).join(',') });
      api.save(o);
    }

    /* ---------- start ---------- */
    if (P.lv) { const lv = P.lv.split(',').map(Number); if (lv.every(v => isFinite(v))) st.leaves = lv.map(v => M.clamp(Math.round(v), -20, 20)); }
    if (P.g) { const gg = decodeGrid(P.g); if (gg) { g = gg; g.diag = st.diag; edited = true; } }
    gMaze.hidden = gAlg.hidden = st.mode !== 'path'; gTree.hidden = st.mode === 'path'; gMode.hidden = mixOn();
    makeRunner(); buildStage();
    if (st.mode === 'path') { if (!g) newGrid(); else { algUI(); resetRuns(); } } else { algUI(); newTree(false); }
    if (st.mode === 'game') syncLeaf();
    const offR = PG.onResize(L.stage, () => draw()), offT = PG.onTheme(() => draw());
    api.about(`<h2>How to use this lab</h2>
<ul><li><b>Path search.</b> Each search starts at the green S and looks for the red G. Press "Expand one" to take a single cell from the frontier (gold squares), or Play. Explored cells are shaded from teal (early) to purple (late) and numbered in the order they were expanded; the orange line is the path found. Moving onto open ground costs 1, mud 5, water 10; with 8 directions a diagonal move costs √2 times as much and may not cut past a wall.</li>
<li><b>Inspect.</b> Hover or click a cell to read its cost so far g, its heuristic h, the true remaining cost h* and f = g + h, its parent, and why it was expanded at that moment: the numbered dots on the grid were the frontier's best entries then, and the purple dashes trace its path back to the start. Esc clears a pin.</li>
<li><b>Edit.</b> Drag S or G anywhere: after a finished search, every search re-runs at once, so you can watch the path follow. The Wall, Mud, Water and Erase tools paint (drag to paint a line); "New maze" draws another.</li>
<li><b>Race.</b> Tick race mode to run two to four searches side by side on the same maze, with nodes expanded, path cost and whether the path is optimal.</li>
<li><b>Game tree.</b> Switch the lab to "Game tree" to step through minimax and alpha-beta pruning on a small tree. Click a node for its value and its α and β at this step, and for the reason a branch was cut. Pin a leaf to change its value.</li>
<li><b>Modes.</b> The tabs above the lab pick a mode for path search; "Classic" is the lab as described above. The other modes add a panel under the grid, and every box in it opens its math in the Inspector. <i>Detective</i> asks why a cell was expanded when it was: the frontier at that moment ranked by its priority (f = g + h for A*, with the real numbers), the path back to the start, and how the cost g adds up move by move. It follows the newest expansion; click an explored cell to ask about that one. <i>Storyteller</i> replays one expansion at a time: take the best cell, test for the goal, try each move out of it (new, cheaper, not cheaper, already explored), and count the frontier after. <i>Showdown</i> runs two searches on the same maze and shades the cells only one of them expanded; the rings A and B mark the step where they first chose differently. <i>Guess first</i> hides the numbers: click the frontier cell you think the search takes next, then see the ranking and keep score.</li>
<li><b>Your own maze.</b> Any grid is yours to draw: pick "Empty", then paint walls, mud and water with the tools in the rail and drag S and G where you want them. The link remembers the maze you drew, in every mode.</li></ul>
<h2>Things to try</h2>
<ul><li><b>Costs matter.</b> Open field with a lake, race breadth-first, uniform cost and A*. Why does breadth-first search wade through the water while the other two walk around it?</li>
<li><b>A good heuristic saves work.</b> A* on a medium maze with the zero heuristic (that is uniform-cost search), then Manhattan. Compare the number of expanded cells: both paths cost the same.</li>
<li><b>Admissibility.</b> Switch to 8 directions and A* with Manhattan on the open field, then with octile. Pin the goal: is the path still optimal? Click cells where the Inspector says h overestimates.</li>
<li><b>Trading quality for speed.</b> Race A* against weighted A* with w = 1, 2, 5 on rooms and doors. How many cells does each expand, and is the path ever worse than w times the optimum?</li>
<li><b>Greedy traps.</b> Draw a U-shaped wall around the goal side facing the start, then run greedy best-first search and A*.</li>
<li><b>Meeting in the middle.</b> Race breadth-first against bidirectional breadth-first on a large empty grid: how many fewer cells does the bidirectional search expand?</li>
<li><b>Pruning.</b> Game tree, textbook values, alpha-beta: which two leaves are never looked at, and why? Then try "Best first" and "Worst first" ordering on the binary depth-4 tree and count the leaves evaluated.</li></ul>
<p>The searches are written from scratch for this page and checked against SciPy: uniform-cost search and A* with every admissible heuristic return the same path cost as SciPy's Dijkstra on the same weighted grid, breadth-first and bidirectional search the fewest moves, weighted A* stays within w times the optimum, and alpha-beta matches a Python reference on the Russell & Norvig tree and on random trees.</p>`);
    return { destroy() { runner && runner.stop(); stopStory(); offR(); offT(); insp.destroy(); modeBar.destroy(); cancelAnimationFrame(dsoon); } };
  });
})();
