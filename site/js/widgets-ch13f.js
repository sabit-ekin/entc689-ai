/* Chapter 13 simulations (section 13.6, agent workflows, reasoning and memory).
   c13fflow  the five workflow patterns: pick one and watch a request flow through the model calls (animation)
   c13fvote  self-consistency: accuracy of a majority (plurality) vote over N sampled answers, exact and simulated
   c13fmem   memory: a conversation fills the context window; keep recent turns, compact, or recall from a store
   Contract: Widgets.NAME(el, ctx) -> { redraw(), onSlide?(), destroy?() }
   Pure logic lives in W.c13flib so it can be tested with node. */
(function () {
  'use strict';
  const root = typeof window !== 'undefined' ? window : globalThis;
  const W = (root.Widgets = root.Widgets || {});
  let uid = 0;
  const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  /* ---------------- pure logic ---------------- */
  function mulberry32(a) {
    return function () {
      a |= 0; a = a + 0x6D2B79F5 | 0;
      let t = Math.imul(a ^ a >>> 15, 1 | a);
      t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
      return ((t ^ t >>> 14) >>> 0) / 4294967296;
    };
  }
  const LF = [0];
  function logFact(n) { while (LF.length <= n) LF.push(LF[LF.length - 1] + Math.log(LF.length)); return LF[n]; }
  // P(more than half of n independent samples are right), each right with probability p.
  function majorityExact(p, n) {
    if (p >= 1) return 1;
    if (p <= 0) return 0;
    let pmf = Math.pow(1 - p, n), s = 0;            // P(k = 0), then pmf(k) = pmf(k-1) * (n-k+1)/k * p/(1-p)
    for (let k = 0; k <= n; k++) {
      if (k > 0) pmf *= (n - k + 1) / k * p / (1 - p);
      if (2 * k > n) s += pmf;
    }
    return s;
  }
  // Plurality vote: the right answer has probability p, the wrong probability is spread evenly over m wrong answers.
  // A tie for the top count is broken at random, so a tie among j answers that includes the right one counts 1/j.
  function pluralityExact(p, n, m) {
    if (m <= 1) {   // one wrong answer: plain majority; with even n a tie counts one half
      let s = majorityExact(p, n);
      if (n % 2 === 0) {
        const k = n / 2, pk = Math.exp(logFact(n) - logFact(k) - logFact(n - k)) * Math.pow(p, k) * Math.pow(1 - p, n - k);
        s += 0.5 * pk;
      }
      return s;
    }
    const q = (1 - p) / m;
    let total = 0;
    const w = new Array(m).fill(0);
    function rec(i, left, c, logc) {
      if (i === m - 1) {
        w[i] = left;
        const lc = logc - logFact(left);
        let mx = 0; for (const x of w) mx = Math.max(mx, x);
        let credit = 0;
        if (c > mx) credit = 1;
        else if (c === mx) { let j = 1; for (const x of w) if (x === c) j++; credit = 1 / j; }
        if (credit) total += credit * Math.exp(lc) * Math.pow(p, c) * Math.pow(q, n - c);
        return;
      }
      for (let x = 0; x <= left; x++) { w[i] = x; rec(i + 1, left - x, c, logc - logFact(x)); }
    }
    for (let c = 0; c <= n; c++) rec(0, n - c, c, logFact(n) - logFact(c));
    return total;
  }
  // Monte Carlo estimate of the same vote: `trials` runs of n samples each.
  function pluralitySim(p, n, m, trials, seed) {
    const r = mulberry32(seed || 1), cnt = new Array(m + 1);
    let wins = 0;
    for (let t = 0; t < trials; t++) {
      cnt.fill(0);
      for (let s = 0; s < n; s++) {
        const u = r();
        if (u < p) cnt[0]++; else cnt[1 + Math.min(m - 1, Math.floor((u - p) / (1 - p) * m))]++;
      }
      let mx = -1, top = [];
      for (let a = 0; a <= m; a++) { if (cnt[a] > mx) { mx = cnt[a]; top = [a]; } else if (cnt[a] === mx) top.push(a); }
      const pick = top.length === 1 ? top[0] : top[Math.floor(r() * top.length)];
      if (pick === 0) wins++;
    }
    return wins / trials;
  }

  /* memory: a 24-turn conversation, each turn about 500 tokens, a window of `cap` blocks */
  const MEM_TURNS = 24;
  const MEM_FACTS = { 2: 'pump P-3 is rated 60 W', 9: 'the budget is $400', 17: 'the test runs on Friday' };
  const MEM_ASKS = { 21: 9, 24: 2 };   // turn that asks -> turn that holds the answer
  function memState(t, strategy, cap) {
    cap = cap || 8;
    const facts = Object.keys(MEM_FACTS).map(Number).filter(f => f <= t);
    const win = [], gone = [];
    let summary = null, recalled = null;
    if (strategy === 'keep') {
      const first = Math.max(1, t - cap + 1);
      for (let k = first; k <= t; k++) win.push({ kind: 'turn', n: k });
      for (let k = 1; k < first; k++) gone.push(k);
    } else if (strategy === 'compact') {
      let folded = 0;                                  // turns 1..folded live only in the summary
      for (let k = 1; k <= t; k++) {
        const blocks = (folded > 0 ? 1 : 0) + (k - folded);
        if (blocks > cap) folded += cap / 2;           // fold the oldest half of the window into the summary
      }
      if (folded > 0) { summary = { kind: 'summary', from: 1, to: folded, keeps: facts.filter(f => f <= folded) }; win.push(summary); }
      for (let k = folded + 1; k <= t; k++) win.push({ kind: 'turn', n: k });
      for (let k = 1; k <= folded; k++) gone.push(k);
    } else {                                           // 'recall': recent turns + one slot for a recalled memory
      const first = Math.max(1, t - (cap - 1) + 1);
      for (let k = first; k <= t; k++) win.push({ kind: 'turn', n: k });
      for (let k = 1; k < first; k++) gone.push(k);
      if (MEM_ASKS[t] && MEM_ASKS[t] < first) { recalled = { kind: 'recalled', n: MEM_ASKS[t] }; win.unshift(recalled); }
    }
    const inWin = new Set(win.filter(b => b.kind !== 'summary').map(b => b.n));
    // usable: in the window, kept in the summary, or (recall memory) saved in the store and fetchable on demand
    const available = strategy === 'recall' ? facts.slice() : facts.filter(f => inWin.has(f) || (summary && summary.keeps.includes(f)));
    let answer = null;
    if (MEM_ASKS[t]) {
      const need = MEM_ASKS[t];
      answer = inWin.has(need) ? (recalled && recalled.n === need ? 'recalled' : 'in window')
        : (summary && summary.keeps.includes(need) ? 'from summary' : 'lost');
    }
    return { win, gone, summary, recalled, facts, available, answer, tokens: win.length * 500 };
  }

  W.c13flib = { majorityExact, pluralityExact, pluralitySim, memState, mulberry32, MEM_FACTS, MEM_ASKS, MEM_TURNS };
  if (typeof document === 'undefined') return;

  const G = () => root.GD;
  const tok = n => G().css(n);
  const reduced = () => (G() && G().reducedMotion) ? G().reducedMotion() : false;
  function whenSeen(el, cb) {
    if (!('IntersectionObserver' in root)) { cb(); return { disconnect() {} }; }
    const io = new IntersectionObserver(es => { if (es.some(e => e.isIntersecting)) { io.disconnect(); cb(); } }, { threshold: 0.35 });
    io.observe(el);
    return io;
  }

  if (!document.getElementById('c13f-style')) {
    const st = document.createElement('style'); st.id = 'c13f-style';
    st.textContent = `
.c13f-wrap { padding: .7em .9em; display: grid; gap: .55em; }
.c13f-wrap > * { min-width: 0; }
.c13f-seg { display: inline-flex; flex-wrap: wrap; border: 1px solid var(--line); border-radius: 8px; overflow: hidden; }
.c13f-seg button { font: 600 .82em var(--ui); padding: .38em .65em; border: 0; border-right: 1px solid var(--line); background: var(--surface); color: var(--ink); cursor: pointer; }
.c13f-seg button:last-child { border-right: 0; }
.c13f-seg button.on { background: var(--p-blue); color: var(--surface); }
.c13f-row { display: flex; flex-wrap: wrap; gap: .45em .9em; align-items: center; font: 600 .82em var(--ui); }
.c13f-row .btns { margin-left: auto; font-size: 1.2em; }
.c13f-svg { width: 100%; height: auto; display: block; max-height: 15em; }
html.slides .c13f-svg { max-height: 12.6em; }
.c13f-svg text { font: 700 13px var(--ui); fill: var(--ink); }
.c13f-svg text.s { font: 500 11px var(--ui); fill: var(--ink-2); }
.c13f-nd rect { fill: var(--ps); stroke: var(--pc); stroke-width: 1.4; transition: stroke-width .25s, opacity .3s; }
.c13f-nd { transition: opacity .3s; }
.c13f-nd.dim { opacity: .35; }
.c13f-nd.on rect { stroke-width: 3.4; }
.c13f-nd.hid { opacity: 0; }
.c13f-ed { fill: none; stroke: var(--line); stroke-width: 2.2; transition: stroke .25s, opacity .3s; }
.c13f-ed.dash { stroke-dasharray: 6 5; }
.c13f-ed.on { stroke: var(--pc); stroke-width: 3; }
.c13f-ed.hid { opacity: 0; }
.c13f-svg text.c13f-el { font: 600 11px var(--ui); fill: var(--ink-2); }
.c13f-dot { fill: var(--p-orange); stroke: var(--surface); stroke-width: 2; }
.c13f-stack { display: grid; }
.c13f-stack > * { grid-area: 1 / 1; visibility: hidden; }
.c13f-stack > .on { visibility: visible; }
.c13f-msg { font: 400 .86em/1.5 var(--ui); background: var(--sunk); border-radius: 8px; padding: .5em .75em; }
.c13f-msg b { color: var(--ink); }
.c13f-card { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: .4em .9em; font: 400 .84em/1.45 var(--ui); }
.c13f-card > div { background: var(--ps); border-radius: 8px; padding: .45em .7em; border-left: 4px solid var(--pc); }
.c13f-card b { display: block; font: 700 .82em var(--ui); letter-spacing: .06em; text-transform: uppercase; color: var(--pc); }
@media (max-width: 560px) { .c13f-card { grid-template-columns: minmax(0, 1fr); } }
.c13f-scroll { overflow-x: auto; }
@media (max-width: 560px) { .c13f-scroll > svg { min-width: 34em; } }
.c13f-mem .blk { stroke-width: 1.4; }
.c13f-mem svg text.n { font: 700 11px var(--mono); fill: var(--ink); }
.c13f-mem svg text.b { font: 700 12px var(--ui); fill: var(--ink-2); }`;
    document.head.appendChild(st);
  }
  function seg(items, on) {
    return `<span class="c13f-seg" role="group">${items.map(([k, l]) => `<button type="button" data-k="${k}" class="${k === on ? 'on' : ''}" aria-pressed="${k === on}">${esc(l)}</button>`).join('')}</span>`;
  }
  function setSeg(el, k) { el.querySelectorAll('.c13f-seg button').forEach(b => { const on = b.dataset.k === k; b.classList.toggle('on', on); b.setAttribute('aria-pressed', on); }); }

  /* ====================================================================
     c13fflow: the five workflow patterns, animated
     ==================================================================== */
  const BOX = (x, y, w, h, t, s, c, extra) => Object.assign({ x, y, w, h, t, s, c }, extra || {});
  const IO = { inp: BOX(8, 94, 62, 38, 'In', '', 'p-rose', { pill: 1 }), out: BOX(650, 94, 62, 38, 'Out', '', 'p-rose', { pill: 1 }) };
  const FLOWS = {
    chain: {
      label: 'Prompt chaining', c: 'p-blue',
      nodes: Object.assign({}, IO, {
        c1: BOX(100, 88, 118, 50, 'LLM call 1', 'outline the steps', 'p-blue'),
        gate: BOX(250, 91, 84, 44, 'Gate', 'code checks it', 'p-purple'),
        c2: BOX(366, 88, 118, 50, 'LLM call 2', 'write each step', 'p-blue'),
        c3: BOX(514, 88, 112, 50, 'LLM call 3', 'make a checklist', 'p-blue'),
        exit: BOX(252, 176, 80, 36, 'Exit', '', 'p-slate')
      }),
      edges: { a: ['inp', 'c1'], b: ['c1', 'gate'], c: ['gate', 'c2', 'pass'], d: ['c2', 'c3'], e: ['c3', 'out'], x: ['gate', 'exit', 'fail', 'dash'] },
      phases: [['a', 'The request: write a test procedure for a pressure sensor.'], ['b', 'Call 1 drafts an outline. The gate is ordinary code: does every step have a pass/fail limit?'],
        ['c', 'The outline passes the gate, so call 2 writes each step in full.'], ['d', 'Call 3 turns the procedure into a checklist for the technician.'], ['e', 'A fixed sequence, written in code. Each call does one small job well.']],
      ex: 'Test procedure for a pressure sensor: outline, check that each step has a pass/fail limit, write the steps, format a checklist.',
      when: 'The task splits cleanly into fixed steps. You trade a little speed for accuracy, and can check the work between steps.'
    },
    route: {
      label: 'Routing', c: 'p-teal',
      nodes: Object.assign({}, IO, {
        rt: BOX(100, 86, 128, 54, 'Router', 'classify the ticket', 'p-teal'),
        r1: BOX(300, 16, 190, 50, 'Wiring question', 'model + electrical manual', 'p-blue'),
        r2: BOX(300, 88, 190, 50, 'Warranty or billing', 'model + policy pages', 'p-gold'),
        r3: BOX(300, 160, 190, 50, 'Simple FAQ', 'small, cheap model', 'p-green')
      }),
      edges: { a: ['inp', 'rt'], b1: ['rt', 'r1', '', 'dash'], b2: ['rt', 'r2', '', 'dash'], b3: ['rt', 'r3', '', 'dash'], c1: ['r1', 'out', '', 'dash'], c2: ['r2', 'out', '', 'dash'], c3: ['r3', 'out', '', 'dash'] },
      phases: [['a', 'A support ticket arrives: "The drive trips when the motor starts."'], ['b1', 'The router (a model or a plain classifier) labels it a wiring question.'],
        ['c1', 'Only the wiring branch runs, with its own prompt and the electrical manual. The other branches stay idle.']],
      ex: 'Support tickets for an equipment maker: wiring questions, warranty and billing, and simple FAQs each get their own prompt, documents or model size.',
      when: 'Inputs fall into distinct kinds that are handled better separately, and the kind can be told reliably.'
    },
    parallel: {
      label: 'Parallelization', c: 'p-gold',
      nodes: Object.assign({}, IO, {
        p1: BOX(150, 16, 190, 50, 'Thermal check', 'LLM call', 'p-gold'),
        p2: BOX(150, 88, 190, 50, 'Noise (EMI) check', 'LLM call', 'p-gold'),
        p3: BOX(150, 160, 190, 50, 'Manufacturability', 'LLM call', 'p-gold'),
        ag: BOX(420, 88, 150, 50, 'Aggregator', 'code merges findings', 'p-purple')
      }),
      edges: { a1: ['inp', 'p1'], a2: ['inp', 'p2'], a3: ['inp', 'p3'], b1: ['p1', 'ag'], b2: ['p2', 'ag'], b3: ['p3', 'ag'], c: ['ag', 'out'] },
      phases: [['a1 a2 a3', 'One circuit-board design goes to three reviewers at the same time (sectioning).'], ['b1 b2 b3', 'Each call checks one aspect only, so each prompt stays short and focused.'],
        ['c', 'Code merges the three lists into one report. Voting is the other variant: the same check run several times.']],
      ex: 'Design review of a circuit board: thermal, electromagnetic interference (EMI) and manufacturability checks run side by side; or run one check three times and vote.',
      when: 'Independent parts can run at once for speed, or several attempts give more confidence than one.'
    },
    orch: {
      label: 'Orchestrator-workers', c: 'p-purple',
      nodes: Object.assign({}, IO, {
        or: BOX(96, 84, 140, 58, 'Orchestrator', 'LLM plans subtasks', 'p-purple'),
        w1: BOX(296, 16, 150, 50, 'Worker: units.py', 'LLM call', 'p-blue', { late: 1 }),
        w2: BOX(296, 88, 150, 50, 'Worker: plots.py', 'LLM call', 'p-blue', { late: 1 }),
        w3: BOX(296, 160, 150, 50, 'Worker: tests', 'LLM call', 'p-blue', { late: 1 }),
        sy: BOX(496, 88, 128, 50, 'Synthesizer', 'LLM combines', 'p-purple')
      }),
      edges: { a: ['inp', 'or'], b1: ['or', 'w1', '', 'late'], b2: ['or', 'w2', '', 'late'], b3: ['or', 'w3', '', 'late'], c1: ['w1', 'sy', '', 'late'], c2: ['w2', 'sy', '', 'late'], c3: ['w3', 'sy', '', 'late'], d: ['sy', 'out'] },
      phases: [['a', 'The request: switch a data-logging program from inches to millimeters.'], ['b1 b2 b3', 'The orchestrator reads the code and decides the subtasks: here three files. Another request would give other subtasks.'],
        ['c1 c2 c3', 'Each worker edits one part and reports back.'], ['d', 'The synthesizer checks the pieces fit and writes one summary of the change.']],
      ex: 'A change that touches several files of a program: the orchestrating model decides which files need edits, workers edit them, and the results are combined.',
      when: 'You cannot list the subtasks in advance: they depend on the input. The model, not your code, splits the job.'
    },
    evalopt: {
      label: 'Evaluator-optimizer', c: 'p-green',
      nodes: Object.assign({}, IO, {
        gen: BOX(120, 88, 140, 50, 'Generator', 'LLM writes a draft', 'p-blue'),
        ev: BOX(420, 88, 140, 50, 'Evaluator', 'LLM grades it', 'p-green')
      }),
      edges: { a: ['inp', 'gen'], b: ['gen', 'ev', 'draft', 'arcup'], f: ['ev', 'gen', 'rejected + feedback', 'arcdn'], c: ['ev', 'out', 'accepted'] },
      phases: [['a', 'The request: a 150-word incident summary that lists every safety action.'], ['b', 'Draft 1 goes to the evaluator, which has a clear checklist.'],
        ['f', 'Rejected: one safety action is missing and it runs 40 words long. The feedback goes back.'], ['b', 'Draft 2 fixes both points.'], ['c', 'Accepted. The loop also needs a limit on rounds, in case it never passes.']],
      ex: 'An incident summary with a word limit that must name every safety action: one call writes, another checks against the list and sends back what is missing.',
      when: 'There are clear criteria for a good answer, and feedback measurably improves the next draft.'
    }
  };
  function anchor(n, side) {
    if (side === 'r') return [n.x + n.w, n.y + n.h / 2];
    if (side === 'l') return [n.x, n.y + n.h / 2];
    if (side === 't') return [n.x + n.w / 2, n.y];
    return [n.x + n.w / 2, n.y + n.h];
  }
  function edgePath(N, e) {
    const a = N[e[0]], b = N[e[1]], kind = e[3] || '';
    if (kind === 'arcup') { const p = anchor(a, 't'), q = anchor(b, 't'); return `M${p[0]},${p[1]} C${p[0] + 40},${p[1] - 70} ${q[0] - 40},${q[1] - 70} ${q[0]},${q[1] - 2}`; }
    if (kind === 'arcdn') { const p = anchor(a, 'b'), q = anchor(b, 'b'); return `M${p[0]},${p[1]} C${p[0] - 40},${p[1] + 70} ${q[0] + 40},${q[1] + 70} ${q[0]},${q[1] + 2}`; }
    if (b.y > a.y + a.h) { const p = anchor(a, 'b'), q = anchor(b, 't'); return `M${p[0]},${p[1]} L${q[0]},${q[1] - 2}`; }
    const p = anchor(a, 'r'), q = anchor(b, 'l');
    if (Math.abs(p[1] - q[1]) < 1) return `M${p[0]},${p[1]} L${q[0] - 2},${q[1]}`;
    const mx = (p[0] + q[0]) / 2;
    return `M${p[0]},${p[1]} C${mx},${p[1]} ${mx},${q[1]} ${q[0] - 2},${q[1]}`;
  }
  function edgeLabelPos(N, e) {
    const a = N[e[0]], b = N[e[1]], kind = e[3] || '';
    if (kind === 'arcup') return [(a.x + a.w / 2 + b.x + b.w / 2) / 2, a.y - 50];
    if (kind === 'arcdn') return [(a.x + a.w / 2 + b.x + b.w / 2) / 2, a.y + a.h + 66];
    if (b.y > a.y + a.h) return [a.x + a.w / 2 + 24, (a.y + a.h + b.y) / 2 + 4];
    return [(a.x + a.w + b.x) / 2, Math.min(a.y + a.h / 2, b.y + b.h / 2) - 8];
  }
  W.c13flib.FLOWS = FLOWS;

  W.c13fflow = function (el) {
    const id = 'c13f' + (++uid), mid = id + 'm';
    let pat = 'chain', phase = -1, raf = 0, timer = 0, seen = null;
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Workflow patterns')}</b><span class="mini">pick a pattern; the orange dot is the request</span></div>
      <div class="c13f-wrap">
        <div class="c13f-row">${seg(Object.entries(FLOWS).map(([k, f]) => [k, f.label]), pat)}
          <span class="btns"><button class="btn primary" data-a="play">Replay</button><button class="btn" data-a="step">Step</button></span></div>
        <div class="c13f-scroll"><svg class="c13f-svg" viewBox="0 0 720 230" role="img" aria-label="Diagram of the chosen workflow pattern; a dot shows the request moving through the model calls."></svg></div>
        <div class="c13f-msg c13f-stack" data-m="msg"></div>
        <div class="c13f-stack" data-m="card">${Object.entries(FLOWS).map(([k, f]) => `<div class="c13f-card ${f.c}" data-k="${k}"><div><b>Engineering example</b>${esc(f.ex)}</div><div><b>Use it when</b>${esc(f.when)}</div></div>`).join('')}</div>
      </div>`;
    const svg = el.querySelector('svg'), $ = s => el.querySelector(s);
    // every phase text of every pattern sits in one grid cell, so the box keeps the height of the longest
    $('[data-m=msg]').innerHTML = Object.entries(FLOWS).map(([k, f]) => f.phases.map((ph, i) => `<div data-k="${k}" data-i="${i}">${esc(ph[1])}</div>`).join('')).join('');
    function build() {
      const F = FLOWS[pat], N = F.nodes;
      const edges = Object.entries(F.edges).map(([k, e]) => {
        const late = e[3] === 'late', cls = 'c13f-ed' + ((e[3] === 'dash') ? ' dash' : '') + (late ? ' hid' : '');
        const lp = edgeLabelPos(N, e);
        return `<path class="${cls} ${F.c}" data-e="${k}" d="${edgePath(N, e)}" marker-end="url(#${mid})"/>` + (e[2] ? `<text class="c13f-el" x="${lp[0]}" y="${lp[1]}" text-anchor="middle">${esc(e[2])}</text>` : '');
      }).join('');
      const nodes = Object.entries(N).map(([k, n]) => {
        const rx = n.pill ? n.h / 2 : 10;
        return `<g class="c13f-nd ${n.c}${n.late ? ' hid' : ''}" data-n="${k}"><rect x="${n.x}" y="${n.y}" width="${n.w}" height="${n.h}" rx="${rx}"/>` +
          `<text x="${n.x + n.w / 2}" y="${n.y + n.h / 2 + (n.s ? -3 : 5)}" text-anchor="middle">${esc(n.t)}</text>` +
          (n.s ? `<text class="s" x="${n.x + n.w / 2}" y="${n.y + n.h / 2 + 13}" text-anchor="middle">${esc(n.s)}</text>` : '') + '</g>';
      }).join('');
      svg.innerHTML = `<defs><marker id="${mid}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" style="fill:var(--ink-2)"/></marker></defs>${edges}${nodes}<g data-m="dots"></g>`;
      el.querySelectorAll('.c13f-card').forEach(c => c.classList.toggle('on', c.dataset.k === pat));
    }
    function show(i, animate) {
      const F = FLOWS[pat], N = F.nodes;
      phase = Math.max(-1, Math.min(F.phases.length - 1, i));
      const done = new Set(), lit = new Set(phase >= 0 ? ['inp'] : []);
      for (let k = 0; k <= phase; k++) F.phases[k][0].split(' ').forEach(e => { done.add(e); lit.add(F.edges[e][1]); });
      const cur = phase >= 0 ? F.phases[phase][0].split(' ') : [];
      el.querySelectorAll('.c13f-ed').forEach(p => {
        const k = p.dataset.e, e = F.edges[k];
        p.classList.toggle('on', done.has(k));
        if (e[3] === 'late') p.classList.toggle('hid', !done.has(k));
      });
      el.querySelectorAll('.c13f-nd').forEach(g => {
        const k = g.dataset.n, n = N[k];
        g.classList.toggle('on', lit.has(k));
        if (n.late) g.classList.toggle('hid', !lit.has(k));
        // in routing, the branches that were not chosen fade once the choice is made
        g.classList.toggle('dim', pat === 'route' && phase >= 1 && (k === 'r2' || k === 'r3'));
      });
      el.querySelectorAll('[data-m=msg] > div').forEach(d => d.classList.toggle('on', d.dataset.k === pat && +d.dataset.i === Math.max(0, phase)));
      const dots = svg.querySelector('[data-m=dots]');
      cancelAnimationFrame(raf);
      dots.innerHTML = cur.map(() => '<circle class="c13f-dot" r="7" cx="-20" cy="-20"/>').join('');
      const paths = cur.map(k => svg.querySelector(`[data-e="${k}"]`)), circles = [...dots.children];
      const t0 = performance.now(), dur = animate && !reduced() ? 750 : 0;
      const f = ts => {
        const u = dur ? Math.max(0, Math.min(1, (ts - t0) / dur)) : 1;
        paths.forEach((p, j) => { const L = p.getTotalLength(), q = p.getPointAtLength(u * L); circles[j].setAttribute('cx', q.x); circles[j].setAttribute('cy', q.y); });
        if (u < 1) raf = requestAnimationFrame(f);
      };
      if (paths.length) raf = requestAnimationFrame(f);
      $('[data-a=step]').disabled = phase >= F.phases.length - 1;
    }
    function stop() { clearInterval(timer); timer = 0; }
    function play() {
      stop();
      const F = FLOWS[pat];
      if (reduced()) { show(F.phases.length - 1, false); return; }
      show(0, true);
      timer = setInterval(() => {
        if (!el.offsetParent) { stop(); show(FLOWS[pat].phases.length - 1, false); return; }
        if (phase >= FLOWS[pat].phases.length - 1) stop(); else show(phase + 1, true);
      }, 1700);
    }
    el.querySelectorAll('.c13f-seg button').forEach(b => b.addEventListener('click', () => { pat = b.dataset.k; setSeg(el, pat); stop(); build(); play(); }));
    $('[data-a=play]').onclick = play;
    $('[data-a=step]').onclick = () => { stop(); show(phase + 1, true); };
    build(); show(FLOWS[pat].phases.length - 1, false);
    seen = whenSeen(el, () => { if (!reduced()) play(); });
    return { redraw() {}, onSlide() {}, destroy() { stop(); cancelAnimationFrame(raf); seen && seen.disconnect(); } };
  };

  /* ====================================================================
     c13fvote: self-consistency, a vote over N sampled answers
     ==================================================================== */
  W.c13fvote = function (el) {
    const id = 'c13f' + (++uid), NMAX = 31, TRIALS = 2000;
    let p = 0.6, n = 5, mode = 'same';
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Self-consistency')}</b><span class="mini">independent samples; line exact, dots simulated (${TRIALS.toLocaleString('en-US')} runs each)</span></div>
      <div class="bench-b">
        <div class="panel"><canvas aria-label="Accuracy of the vote against the number of samples N, with a dashed line at the accuracy of one sample"></canvas></div>
        <div class="panel">
          <div class="ctl"><div class="r"><label for="${id}-p">One sample is right with probability p</label><output id="${id}-po">0.60</output></div>
            <input type="range" id="${id}-p" min="0.05" max="0.95" step="0.05" value="0.6"></div>
          <div class="ctl"><div class="r"><label for="${id}-n">Samples N (odd)</label><output id="${id}-no">5</output></div>
            <input type="range" id="${id}-n" min="1" max="${NMAX}" step="2" value="5"></div>
          <div class="c13f-row"><span>Wrong answers</span>${seg([['same', 'all agree'], ['spread', 'spread over 3']], mode)}</div>
          <div class="metrics"><div><b data-m="one">-</b><span>one sample</span></div><div><b data-m="ex">-</b><span>vote, exact</span></div><div><b data-m="mc">-</b><span>vote, simulated</span></div></div>
          <div class="c13f-msg c13f-stack" data-m="msg"><div data-k="up">Voting <b>helps</b>: the right answer is the most likely single answer, so more samples make it win more often.</div><div data-k="down">Voting <b>hurts</b>: a wrong answer is the most likely single answer, so more samples make that wrong answer win more often.</div><div data-k="flat">Voting <b>barely changes</b> the accuracy: the right answer and the top wrong answer are about equally likely.</div></div>
        </div>
      </div>`;
    const cv = el.querySelector('canvas'), $ = s => el.querySelector(s);
    const m = () => (mode === 'same' ? 1 : 3);
    let curve = [], dots = [];
    function compute() {
      curve = []; dots = [];
      for (let k = 1; k <= NMAX; k += 2) {
        curve.push([k, pluralityExact(p, k, m())]);
        dots.push([k, pluralitySim(p, k, m(), TRIALS, 1000 + k)]);
      }
    }
    function metrics() {
      const ex = pluralityExact(p, n, m()), mc = dots[(n - 1) / 2][1];
      $('[data-m=one]').textContent = p.toFixed(2);
      $('[data-m=ex]').textContent = ex.toFixed(3);
      $('[data-m=mc]').textContent = mc.toFixed(3);
      const big = pluralityExact(p, NMAX, m());
      const k = Math.abs(big - p) < 0.01 ? 'flat' : (big > p ? 'up' : 'down');
      el.querySelectorAll('[data-m=msg] > div').forEach(d => d.classList.toggle('on', d.dataset.k === k));
    }
    function draw() {
      if (!cv.offsetParent) return;
      const { ctx, w, h } = G().fit(cv, 1.45);
      ctx.clearRect(0, 0, w, h);
      const font = tok('--ui'), ink = tok('--ink'), ink2 = tok('--ink-2'), line = tok('--line'), blue = tok('--p-blue'), orange = tok('--p-orange'), slate = tok('--p-slate');
      const fs = Math.max(11, Math.round(w / 40));
      const L = fs * 3.2, R = 12, T = 12, B = fs * 3;
      const X = k => L + (k - 1) / (NMAX - 1) * (w - L - R), Y = v => T + (1 - v) * (h - T - B);
      ctx.font = `600 ${fs}px ${font}`; ctx.fillStyle = ink2; ctx.strokeStyle = line; ctx.lineWidth = 1;
      for (let v = 0; v <= 1.0001; v += 0.25) {
        ctx.beginPath(); ctx.moveTo(L, Y(v)); ctx.lineTo(w - R, Y(v)); ctx.stroke();
        ctx.textAlign = 'right'; ctx.textBaseline = 'middle'; ctx.fillText(v.toFixed(2), L - 6, Y(v));
      }
      ctx.textAlign = 'center'; ctx.textBaseline = 'top';
      [1, 5, 11, 15, 21, 25, 31].forEach(k => ctx.fillText(String(k), X(k), h - B + 6));
      ctx.fillText('number of samples N', (L + w - R) / 2, h - B + 8 + fs);
      // one sample: dashed line at p
      ctx.setLineDash([6, 5]); ctx.strokeStyle = slate; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(L, Y(p)); ctx.lineTo(w - R, Y(p)); ctx.stroke(); ctx.setLineDash([]);
      ctx.fillStyle = slate; ctx.textAlign = 'right'; ctx.textBaseline = p > 0.85 ? 'top' : 'bottom'; ctx.fillText('one sample', w - R - 4, Y(p) + (p > 0.85 ? 4 : -3));
      // exact curve
      ctx.strokeStyle = blue; ctx.lineWidth = 3; ctx.beginPath();
      curve.forEach(([k, v], i) => (i ? ctx.lineTo(X(k), Y(v)) : ctx.moveTo(X(k), Y(v)))); ctx.stroke();
      // simulated dots
      ctx.fillStyle = orange;
      dots.forEach(([k, v]) => { ctx.beginPath(); ctx.arc(X(k), Y(v), Math.max(2.5, fs / 4.5), 0, 2 * Math.PI); ctx.fill(); });
      // current N
      const v = pluralityExact(p, n, m()), right = X(n) > w * 0.7;
      ctx.strokeStyle = ink; ctx.lineWidth = 2.2; ctx.beginPath(); ctx.arc(X(n), Y(v), fs / 1.6, 0, 2 * Math.PI); ctx.stroke();
      ctx.fillStyle = ink; ctx.textAlign = right ? 'right' : 'left'; ctx.textBaseline = v > 0.85 ? 'top' : 'bottom';
      ctx.fillText(`N = ${n}: ${v.toFixed(3)}`, X(n) + (right ? -fs : fs), Y(v) + (v > 0.85 ? fs * 0.8 : -4));
    }
    function update(full) { if (full) compute(); metrics(); draw(); }
    $('#' + id + '-p').addEventListener('input', e => { p = +e.target.value; $('#' + id + '-po').textContent = p.toFixed(2); update(true); });
    $('#' + id + '-n').addEventListener('input', e => { n = +e.target.value; $('#' + id + '-no').textContent = n; update(false); });
    el.querySelectorAll('.c13f-seg button').forEach(b => b.addEventListener('click', () => { mode = b.dataset.k; setSeg(el, mode); update(true); }));
    update(true);
    return { redraw: draw, onSlide() { draw(); }, destroy() {} };
  };

  /* ====================================================================
     c13fmem: what stays in the context window
     ==================================================================== */
  W.c13fmem = function (el) {
    const id = 'c13f' + (++uid), CAP = 8;
    let t = MEM_TURNS, strat = 'keep', timer = 0;
    const MSG = {
      keep: 'Keep recent turns: when the window is full, the oldest turn is dropped. Simple and cheap, but whatever was said early is gone for good.',
      compact: 'Compaction: when the window is full, the oldest half is replaced by a summary that keeps names, numbers and decisions. A real summary can still lose a detail.',
      recall: 'Recall memory: every turn is also saved in a store outside the model. When a turn needs an old fact, the most relevant saved turn is fetched back into the window.'
    };
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Memory')}</b><span class="mini">24 turns of about 500 tokens; the window holds 8 blocks (4,000 tokens)</span></div>
      <div class="c13f-wrap c13f-mem">
        <div class="c13f-row">${seg([['keep', 'Keep recent'], ['compact', 'Compaction'], ['recall', 'Recall memory']], strat)}
          <span class="btns"><button class="btn primary" data-a="play">Play</button><button class="btn" data-a="step">Next turn</button></span></div>
        <div class="ctl"><div class="r"><label for="${id}-t">Turn of the conversation</label><output id="${id}-to">${t}</output></div>
          <input type="range" id="${id}-t" min="1" max="${MEM_TURNS}" step="1" value="${t}"></div>
        <div class="c13f-scroll"><svg class="c13f-svg" viewBox="0 0 720 232" role="img" aria-label="Top: all turns so far, with the three facts marked. Middle: the eight blocks in the context window. Bottom: what happened to the older turns."></svg></div>
        <div class="metrics"><div><b data-m="tok">-</b><span>tokens in the window</span></div><div><b data-m="facts">-</b><span>facts still usable</span></div><div><b data-m="ans">-</b><span>questions at turns 21 and 24</span></div></div>
        <div class="c13f-msg c13f-stack" data-m="msg">${Object.entries(MSG).map(([k, s]) => `<div data-k="${k}">${esc(s)}</div>`).join('')}</div>
      </div>`;
    const svg = el.querySelector('svg'), $ = s => el.querySelector(s);
    function draw() {
      const S = memState(t, strat, CAP);
      const col = k => (MEM_FACTS[k] ? 'p-gold' : (MEM_ASKS[k] ? 'p-blue' : 'p-slate'));
      let s = '';
      // row 1: the conversation so far
      s += `<text class="b" x="10" y="16">Conversation so far</text>`;
      for (let k = 1; k <= MEM_TURNS; k++) {
        const x = 10 + (k - 1) * 29, on = k <= t, inw = S.win.some(b => b.kind !== 'summary' && b.n === k);
        s += `<g class="${col(k)}"><rect class="blk" x="${x}" y="24" width="25" height="25" rx="5" style="fill:${on ? 'var(--ps)' : 'none'};stroke:var(--pc);opacity:${on ? 1 : 0.3};stroke-width:${inw ? 3.2 : 1.2}"/>` +
          `<text class="n" x="${x + 12.5}" y="41" text-anchor="middle" style="opacity:${on ? 1 : 0.35}">${k}</text></g>`;
      }
      s += `<g class="p-gold"><rect x="10" y="57" width="11" height="11" rx="3" style="fill:var(--ps);stroke:var(--pc)"/></g><text class="s" x="26" y="67">a fact to remember</text>` +
        `<g class="p-blue"><rect x="150" y="57" width="11" height="11" rx="3" style="fill:var(--ps);stroke:var(--pc)"/></g><text class="s" x="166" y="67">a question that needs an old fact</text>` +
        `<text class="s" x="380" y="67">thick border: in the window now</text>`;
      // row 2: the window
      s += `<text class="b" x="10" y="96">Context window: what the model reads at turn ${t}</text>`;
      s += `<rect x="6" y="104" width="708" height="58" rx="10" style="fill:none;stroke:var(--p-blue);stroke-width:2"/>`;
      for (let j = 0; j < CAP; j++) {
        const b = S.win[j], x = 14 + j * 87.5;
        if (!b) { s += `<rect x="${x}" y="112" width="80" height="42" rx="7" style="fill:none;stroke:var(--line);stroke-dasharray:5 4"/>`; continue; }
        const c = b.kind === 'summary' ? 'p-purple' : (b.kind === 'recalled' ? 'p-teal' : col(b.n));
        const lab = b.kind === 'summary' ? `summary 1–${b.to}` : `turn ${b.n}`;
        const sub = b.kind === 'summary' ? `${b.keeps.length} fact${b.keeps.length === 1 ? '' : 's'} kept` : (b.kind === 'recalled' ? 'recalled' : (MEM_FACTS[b.n] ? 'fact' : (MEM_ASKS[b.n] ? 'question' : 'chat')));
        s += `<g class="${c}"><rect class="blk" x="${x}" y="112" width="80" height="42" rx="7" style="fill:var(--ps);stroke:var(--pc)"/>` +
          `<text class="n" x="${x + 40}" y="130" text-anchor="middle">${lab}</text><text class="s" x="${x + 40}" y="146" text-anchor="middle">${sub}</text></g>`;
      }
      // row 3: outside the window
      const outLab = strat === 'keep' ? 'Dropped for good' : (strat === 'compact' ? 'Folded into the summary' : 'Saved in the memory store (searchable)');
      s += `<text class="b" x="10" y="190">${outLab}: ${S.gone.length ? (S.gone.length === 1 ? 'turn 1' : `turns 1–${S.gone.length}`) : 'nothing yet'}</text>`;
      S.gone.forEach((k, j) => {
        const x = 10 + j * 29, c = col(k);
        const st = strat === 'keep' ? 'fill:none;stroke:var(--pc);stroke-dasharray:3 3;opacity:.5' : (strat === 'compact' ? 'fill:var(--p-purple-soft);stroke:var(--p-purple);opacity:.75' : 'fill:var(--ps);stroke:var(--pc)');
        s += `<g class="${c}"><rect class="blk" x="${x}" y="200" width="25" height="25" rx="5" style="${st}"/><text class="n" x="${x + 12.5}" y="217" text-anchor="middle" style="opacity:${strat === 'keep' ? 0.45 : 1}">${k}</text></g>`;
      });
      svg.innerHTML = s;
      $('[data-m=tok]').textContent = S.tokens.toLocaleString('en-US');
      $('[data-m=facts]').textContent = `${S.available.length} of ${S.facts.length}`;
      const ok = a => (a === 'lost' ? 'lost' : 'answered');
      const a21 = memState(21, strat, CAP).answer, a24 = memState(24, strat, CAP).answer;
      $('[data-m=ans]').textContent = t < 21 ? 'not asked yet' : (t < 24 ? `${ok(a21)} / -` : `${ok(a21)} / ${ok(a24)}`);
      el.querySelectorAll('[data-m=msg] > div').forEach(d => d.classList.toggle('on', d.dataset.k === strat));
      $('#' + id + '-to').textContent = t; $('#' + id + '-t').value = t;
      $('[data-a=step]').disabled = t >= MEM_TURNS;
    }
    function stop() { clearInterval(timer); timer = 0; $('[data-a=play]').textContent = 'Play'; }
    function play() {
      if (timer) { stop(); return; }
      if (reduced()) { t = MEM_TURNS; draw(); return; }
      if (t >= MEM_TURNS) t = 0;
      $('[data-a=play]').textContent = 'Pause';
      timer = setInterval(() => { if (!el.offsetParent) { stop(); return; } t++; draw(); if (t >= MEM_TURNS) stop(); }, 650);
    }
    $('#' + id + '-t').addEventListener('input', e => { stop(); t = +e.target.value; draw(); });
    el.querySelectorAll('.c13f-seg button').forEach(b => b.addEventListener('click', () => { strat = b.dataset.k; setSeg(el, strat); draw(); }));
    $('[data-a=play]').onclick = play;
    $('[data-a=step]').onclick = () => { stop(); t = Math.min(MEM_TURNS, t + 1); draw(); };
    draw();
    return { redraw: draw, onSlide() { draw(); }, destroy() { stop(); } };
  };
})();
