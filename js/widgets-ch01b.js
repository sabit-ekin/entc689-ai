/* Chapter 1 animations and figures (second file).
   c1gpu      CPU vs GPU: the same pile of tasks on a few fast cores or many simple ones
   c1agent    an agent loop, step by step: goal, model, tool calls, results, answer
   c1booms    AI's booms and winters, 1950 to today, drawn as it goes (an illustration, not data)
   c1imagenet ImageNet challenge winners' top-5 error by year, with the human estimate
   c1million  time for online services to reach one million users (Statista, 2023)
   Contract: Widgets.NAME(el, ctx) -> { redraw(), onSlide?(), destroy?() }
   Animations play once when they first scroll into view (or when their slide opens), have a Replay
   button, and jump straight to the end state when the reader prefers reduced motion.
   Pure logic lives in W.c1blib so it can be tested with node. */
(function () {
  'use strict';
  const root = typeof window !== 'undefined' ? window : globalThis;
  const W = (root.Widgets = root.Widgets || {});
  let uid = 0;
  const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  /* ---------------- pure logic ---------------- */
  // Tasks finished by time t on `cores` cores, each task taking `dur` time units.
  // parallel: tasks are independent; otherwise each task needs the previous one's result.
  function doneAt(t, n, cores, dur, parallel) {
    if (!parallel) return Math.min(n, Math.floor(t / dur + 1e-9));
    return Math.min(n, cores * Math.floor(t / dur + 1e-9));
  }
  function finishTime(n, cores, dur, parallel) {
    return parallel ? Math.ceil(n / cores) * dur : n * dur;
  }
  W.c1blib = { doneAt, finishTime };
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

  if (!document.getElementById('c1b-style')) {
    const st = document.createElement('style'); st.id = 'c1b-style';
    st.textContent = `
.c1b-wrap { padding: .8em .9em; display: grid; gap: .6em; }
.c1b-wrap canvas { width: 100%; display: block; }
.c1b-row { display: flex; flex-wrap: wrap; gap: .5em 1em; align-items: center; font: 600 .82em var(--ui); }
.c1b-seg { display: inline-flex; border: 1px solid var(--line); border-radius: 8px; overflow: hidden; }
.c1b-seg button { font: 600 .92em var(--ui); padding: .4em .7em; border: 0; background: var(--surface); color: var(--ink); cursor: pointer; }
.c1b-seg button.on { background: var(--ink); color: var(--surface); }
.c1b-legend { display: flex; gap: 1em; flex-wrap: wrap; font: 600 .78em var(--ui); color: var(--ink-2); }
.c1b-legend i { display: inline-block; width: .9em; height: .9em; border-radius: 3px; vertical-align: -.12em; margin-right: .35em; }
.c1b-msg { font: 400 .86em/1.5 var(--ui); background: var(--sunk); border-radius: 8px; padding: .55em .75em; min-height: 3.1em; }
.c1b-msg b { color: var(--ink); }
.c1-agent svg { width: 100%; height: auto; display: block; max-height: 15em; }
.c1-agent .nd rect { stroke-width: 1.6; transition: stroke-width .2s, filter .2s; }
.c1-agent .nd text { font: 700 13px var(--ui); fill: var(--ink); pointer-events: none; }
.c1-agent .nd text.s { font: 500 11px var(--ui); fill: var(--ink-2); }
.c1-agent .nd.on rect { stroke-width: 3.6; }
.c1-agent .ed { fill: none; stroke: var(--line); stroke-width: 2.2; transition: stroke .2s; }
.c1-agent .ed.on { stroke: var(--pc); stroke-width: 3.4; }
.c1-agent .dot { fill: var(--pc); }
.c1-trace { list-style: none; margin: 0; padding: 0; display: grid; gap: .3em; font: 400 .8em/1.4 var(--mono); max-height: 11.5em; overflow-y: auto; }
.c1-trace li { padding: .3em .55em; border-radius: 6px; border-left: 4px solid var(--pc); background: var(--ps); opacity: .35; }
.c1-trace li.done { opacity: 1; }
.c1-trace li b { font: 700 .92em var(--ui); color: var(--pc); margin-right: .4em; text-transform: uppercase; letter-spacing: .05em; }
html.slides .c1-trace { max-height: 9.5em; }
.c1-trace::after { content: ""; height: 7em; }   /* room to scroll the last steps to the top edge */`;
    document.head.appendChild(st);
  }

  /* ====================================================================
     c1gpu: few fast cores or many simple ones
     ==================================================================== */
  W.c1gpu = function (el) {
    const id = 'c1gpu' + (++uid);
    const CPU = { cores: 8, dur: 1 }, GPUc = { cores: 256, dur: 4 };
    let n = 512, parallel = true, t = 0, raf = 0, last = 0, seen = null;
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'CPU and GPU')}</b><span class="mini">toy numbers: 8 fast cores vs 256 cores that are 4 times slower</span></div>
      <div class="bench-b">
        <div class="panel"><canvas aria-label="Two grids of tasks filling up: one for the CPU, one for the GPU"></canvas></div>
        <div class="panel">
          <div class="ctl"><div class="r"><label for="${id}-n">Number of tasks</label><output id="${id}-no">512</output></div>
            <input type="range" id="${id}-n" min="64" max="2048" step="64" value="512"></div>
          <div class="c1b-row"><span>Tasks are</span><span class="c1b-seg"><button class="on" data-p="1">independent</button><button data-p="0">a chain</button></span></div>
          <div class="btns"><button class="btn primary" data-a="play">Run</button><button class="btn" data-a="end">Jump to end</button></div>
          <div class="metrics"><div><b data-m="cpu">-</b><span>CPU time</span></div><div><b data-m="gpu">-</b><span>GPU time</span></div><div><b data-m="sp">-</b><span>GPU speed-up</span></div></div>
          <div class="c1b-msg" data-m="msg"></div>
        </div>
      </div>`;
    const cv = el.querySelector('canvas'), $ = s => el.querySelector(s);
    const tEnd = () => Math.max(finishTime(n, CPU.cores, CPU.dur, parallel), finishTime(n, GPUc.cores, GPUc.dur, parallel));
    function metrics() {
      const a = finishTime(n, CPU.cores, CPU.dur, parallel), b = finishTime(n, GPUc.cores, GPUc.dur, parallel);
      $('[data-m=cpu]').textContent = a + ' units'; $('[data-m=gpu]').textContent = b + ' units';
      $('[data-m=sp]').textContent = (a / b >= 1 ? (a / b).toFixed(a / b >= 10 ? 0 : 1) + '×' : (a / b).toFixed(2) + '×');
      $('[data-m=msg]').textContent = parallel
        ? 'Independent tasks, like the multiply-adds inside a matrix product, can all run at once. Many simple cores win.'
        : 'When each task needs the previous result, only one core can work at a time. The faster core wins.';
    }
    function draw() {
      if (!cv.offsetParent) return;
      const { ctx, w, h } = G().fit(cv, 1.55);
      ctx.clearRect(0, 0, w, h);
      const font = tok('--ui'), ink = tok('--ink'), ink2 = tok('--ink-2'), line = tok('--line'), sunk = tok('--sunk');
      const lanes = [{ name: 'CPU', sub: CPU.cores + ' fast cores', spec: CPU, col: tok('--p-blue') }, { name: 'GPU', sub: GPUc.cores + ' simple cores', spec: GPUc, col: tok('--p-green') }];
      const cols = Math.ceil(Math.sqrt(n * 3.2)), rows = Math.ceil(n / cols);
      const lh = h / 2, pad = 8, top = Math.max(26, Math.round(w / 22));
      lanes.forEach((L, li) => {
        const y0 = li * lh;
        const done = doneAt(t, n, L.spec.cores, L.spec.dur, parallel);
        const busy = parallel ? Math.min(n - done, L.spec.cores) : (done < n ? 1 : 0);
        const fin = finishTime(n, L.spec.cores, L.spec.dur, parallel);
        ctx.fillStyle = ink; ctx.font = `700 ${Math.max(13, Math.round(w / 32))}px ${font}`; ctx.textBaseline = 'alphabetic';
        ctx.fillText(L.name, pad, y0 + top - 8);
        const nw = ctx.measureText(L.name).width;
        ctx.fillStyle = ink2; ctx.font = `600 ${Math.max(11, Math.round(w / 44))}px ${font}`;
        ctx.fillText(L.sub, pad + nw + 8, y0 + top - 8);
        ctx.textAlign = 'right';
        ctx.fillText(done >= n ? `done at t = ${fin}` : `t = ${t.toFixed(1)} · ${done} of ${n}`, w - pad, y0 + top - 8);
        ctx.textAlign = 'left';
        const gw = w - 2 * pad, gh = lh - top - 10, cs = Math.min(gw / cols, gh / rows), gap = cs > 5 ? 1 : 0;
        for (let k = 0; k < n; k++) {
          const cx = pad + (k % cols) * cs, cy = y0 + top + Math.floor(k / cols) * cs;
          if (k < done) ctx.fillStyle = L.col;
          else if (k < done + busy) { ctx.fillStyle = L.col; ctx.globalAlpha = 0.35; }
          else ctx.fillStyle = sunk;
          ctx.fillRect(cx, cy, cs - gap, cs - gap);
          ctx.globalAlpha = 1;
        }
        if (li === 0) { ctx.strokeStyle = line; ctx.beginPath(); ctx.moveTo(0, lh - 2); ctx.lineTo(w, lh - 2); ctx.stroke(); }
      });
    }
    function stop() { cancelAnimationFrame(raf); raf = 0; }
    function play() {
      stop(); metrics();
      if (reduced()) { t = tEnd(); draw(); return; }
      t = 0; last = 0;
      const total = tEnd(), secs = 4.5;
      const step = ts => {
        if (!cv.offsetParent) { stop(); return; }
        if (!last) last = ts;
        t = Math.min(total, t + (ts - last) / 1000 * total / secs); last = ts;
        draw();
        if (t < total) raf = requestAnimationFrame(step); else raf = 0;
      };
      raf = requestAnimationFrame(step);
    }
    $('#' + id + '-n').addEventListener('input', e => { n = +e.target.value; $('#' + id + '-no').textContent = n; stop(); t = tEnd(); metrics(); draw(); });
    el.querySelectorAll('[data-p]').forEach(b => b.addEventListener('click', () => {
      parallel = b.dataset.p === '1'; el.querySelectorAll('[data-p]').forEach(x => x.classList.toggle('on', x === b)); play();
    }));
    $('[data-a=play]').onclick = play;
    $('[data-a=end]').onclick = () => { stop(); t = tEnd(); draw(); };
    t = tEnd(); metrics(); draw();
    seen = whenSeen(el, () => { if (!reduced()) play(); });
    return { redraw: draw, onSlide() { draw(); }, destroy() { stop(); seen && seen.disconnect(); } };
  };

  /* ====================================================================
     c1agent: one task, traced around the loop
     ==================================================================== */
  W.c1agent = function (el) {
    // Nodes of the loop and the edges between them
    const N = {
      goal: { x: 10, y: 70, w: 110, h: 56, t: 'Goal', s: 'from you', c: 'p-slate' },
      llm: { x: 190, y: 62, w: 150, h: 72, t: 'Language model', s: 'thinks, picks a step', c: 'p-purple' },
      tools: { x: 420, y: 8, w: 150, h: 64, t: 'Tools', s: 'files · Python · web', c: 'p-teal' },
      mem: { x: 420, y: 124, w: 150, h: 64, t: 'Notes / memory', s: 'what it has learned', c: 'p-gold' },
      ans: { x: 640, y: 70, w: 110, h: 56, t: 'Answer', s: 'back to you', c: 'p-green' }
    };
    const E = {
      'goal-llm': 'M120,98 L188,98', 'llm-tools': 'M300,62 C330,30 380,30 418,36', 'tools-llm': 'M418,58 C380,64 350,80 342,88',
      'llm-mem': 'M300,134 C330,166 380,166 418,160', 'mem-llm': 'M418,140 C380,132 350,116 342,110', 'llm-ans': 'M340,98 C470,98 520,98 638,98'
    };
    const STEPS = [
      { n: ['goal'], e: ['goal-llm'], c: 'p-slate', k: 'goal', m: 'You: "Which month had the most sales in sales.csv? Make a plot too."' },
      { n: ['llm'], e: [], c: 'p-purple', k: 'think', m: 'I need to see the file before I can answer. Read it first.' },
      { n: ['tools'], e: ['llm-tools'], c: 'p-teal', k: 'call', m: 'read_file("sales.csv")' },
      { n: ['llm'], e: ['tools-llm'], c: 'p-teal', k: 'result', m: '12 rows: month, units. Columns look clean.' },
      { n: ['mem'], e: ['llm-mem'], c: 'p-gold', k: 'note', m: 'File has 12 monthly rows; column "units" is the sales count.' },
      { n: ['tools'], e: ['llm-tools'], c: 'p-teal', k: 'call', m: 'run_python("df.units.idxmax(); plot units by month")' },
      { n: ['llm'], e: ['tools-llm'], c: 'p-teal', k: 'result', m: 'max at July; saved plot.png' },
      { n: ['llm'], e: ['mem-llm'], c: 'p-purple', k: 'think', m: 'I have the month and the plot. The goal is met, so stop calling tools.' },
      { n: ['ans'], e: ['llm-ans'], c: 'p-green', k: 'answer', m: 'July had the most sales. The plot is attached. (The file and its numbers are made up for this demo.)' }
    ];
    const nodes = Object.entries(N).map(([k, v]) => `<g class="nd ${v.c}" data-n="${k}"><rect class="pf" x="${v.x}" y="${v.y}" width="${v.w}" height="${v.h}" rx="10" style="fill:var(--ps);stroke:var(--pc)"/><text x="${v.x + v.w / 2}" y="${v.y + v.h / 2 - 2}" text-anchor="middle">${v.t}</text><text class="s" x="${v.x + v.w / 2}" y="${v.y + v.h / 2 + 15}" text-anchor="middle">${v.s}</text></g>`).join('');
    const edges = Object.entries(E).map(([k, d]) => `<path class="ed" data-e="${k}" d="${d}" marker-end="url(#c1am${uid + 1})"/>`).join('');
    const mid = 'c1am' + (++uid);
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'An agent at work')}</b><span class="mini">one goal, traced step by step</span></div>
      <div class="c1b-wrap c1-agent">
        <svg viewBox="0 0 760 196" role="img" aria-label="Agent loop: a goal goes to a language model, which calls tools, keeps notes, reads results, and finally gives an answer.">
          <defs><marker id="${mid}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" style="fill:var(--ink-2)"/></marker></defs>
          ${edges}${nodes}<circle class="dot" r="6" cx="-20" cy="-20"/>
        </svg>
        <ol class="c1-trace">${STEPS.map(s => `<li class="${s.c}"><b>${s.k}</b>${esc(s.m)}</li>`).join('')}</ol>
        <div class="btns"><button class="btn" data-a="reset">Reset</button><button class="btn" data-a="step">Step</button><button class="btn primary" data-a="play">Play</button></div>
      </div>`;
    const $ = s => el.querySelector(s), lis = [...el.querySelectorAll('.c1-trace li')], dot = $('.dot');
    let cur = -1, timer = 0, seen = null, anim = 0;
    function moveDot(edge, cls) {
      cancelAnimationFrame(anim);
      const p = edge && el.querySelector(`[data-e="${edge}"]`);
      if (!p) { dot.setAttribute('cx', -20); return; }
      dot.setAttribute('class', 'dot ' + cls);
      const L = p.getTotalLength(), t0 = performance.now(), dur = reduced() ? 0 : 600;
      const f = ts => {
        const u = dur ? Math.min(1, (ts - t0) / dur) : 1, q = p.getPointAtLength(u * L);
        dot.setAttribute('cx', q.x); dot.setAttribute('cy', q.y);
        if (u < 1) anim = requestAnimationFrame(f);
      };
      anim = requestAnimationFrame(f);
    }
    function show(i) {
      cur = Math.max(-1, Math.min(STEPS.length - 1, i));
      const s = STEPS[cur];
      el.querySelectorAll('.nd').forEach(g => g.classList.toggle('on', !!s && s.n.includes(g.dataset.n)));
      el.querySelectorAll('.ed').forEach(p => { const on = !!s && s.e.includes(p.dataset.e); p.classList.toggle('on', on); p.setAttribute('class', 'ed' + (on ? ' on ' + s.c : '')); });
      lis.forEach((li, k) => li.classList.toggle('done', k <= cur));
      if (lis[cur]) {   // scroll by whole steps: the first visible step starts at the top edge, so no step shows half cut
        const box = lis[cur].parentElement, top = li => li.offsetTop - lis[0].offsetTop, bottom = top(lis[cur]) + lis[cur].offsetHeight;
        let k = 0; while (k < cur && bottom - top(lis[k]) > box.clientHeight) k++;
        box.scrollTop = top(lis[k]);
      }
      moveDot(s && s.e[0], s ? s.c : '');
      $('[data-a=step]').disabled = cur >= STEPS.length - 1;
    }
    function stop() { clearInterval(timer); timer = 0; $('[data-a=play]').textContent = 'Play'; }
    function play() {
      if (timer) { stop(); return; }
      if (reduced()) { show(STEPS.length - 1); return; }
      if (cur >= STEPS.length - 1) show(-1);
      $('[data-a=play]').textContent = 'Pause';
      show(cur + 1);
      timer = setInterval(() => { if (!el.offsetParent) { stop(); return; } if (cur >= STEPS.length - 1) stop(); else show(cur + 1); }, 1500);
    }
    $('[data-a=reset]').onclick = () => { stop(); show(-1); };
    $('[data-a=step]').onclick = () => { stop(); show(cur + 1); };
    $('[data-a=play]').onclick = play;
    show(STEPS.length - 1);
    seen = whenSeen(el, () => { if (!reduced()) { show(-1); play(); } });
    return { redraw() {}, onSlide() {}, destroy() { stop(); cancelAnimationFrame(anim); seen && seen.disconnect(); } };
  };
  /* ====================================================================
     shared: a replayable SVG animation driver
     ==================================================================== */
  function animator(el, dur, frame) {
    let raf = 0, t0 = 0, seen = null;
    const stop = () => { cancelAnimationFrame(raf); raf = 0; };
    const end = () => { stop(); frame(1); };
    function play() {
      stop();
      if (reduced()) { frame(1); return; }
      t0 = 0;
      const f = ts => {
        if (!el.offsetParent) { end(); return; }
        if (!t0) t0 = ts;
        const u = Math.min(1, (ts - t0) / dur);
        frame(u);
        if (u < 1) raf = requestAnimationFrame(f); else raf = 0;
      };
      raf = requestAnimationFrame(f);
    }
    frame(1);
    seen = whenSeen(el, () => { if (!reduced()) play(); });
    return { play, end, destroy() { stop(); seen && seen.disconnect(); } };
  }

  /* ====================================================================
     c1booms: booms and winters
     ==================================================================== */
  const BOOM_CURVE = [[1950, .08], [1956, .32], [1962, .5], [1968, .58], [1972, .5], [1974, .3], [1977, .18], [1980, .3], [1984, .62], [1987, .62], [1989, .35], [1993, .22],
    [1997, .32], [2003, .34], [2009, .42], [2012, .55], [2016, .72], [2020, .78], [2022, .93], [2025, 1]];
  // label offsets computed so that no label touches the curve, a marker, a winter title or the axis title
  const BOOM_EVENTS = [[1956, 'Dartmouth', -4, 18, 'start'], [1958, 'Perceptron', 10, 10, 'start'], [1969, 'Perceptrons book', -70, -12, 'start'], [1986, 'Backpropagation', -68, -12, 'start'],
    [1997, 'Deep Blue', -46, -12, 'start'], [2012, 'AlexNet', -78, -12, 'start'], [2017, 'Transformer', -88, -12, 'start'], [2022, 'ChatGPT', -76, -12, 'start']];
  const BOOM_ERAS = [[1956, 1974, 'Symbolic AI', 'p-purple'], [1980, 1987, 'Expert systems', 'p-orange'], [1993, 2012, 'Machine learning', 'p-teal'], [2012, 2022, 'Deep learning', 'p-green'], [2022, 2025.6, 'Gen AI', 'p-rose']];
  W.c1booms = function (el) {
    const X = y => 50 + (y - 1950) / 76 * 690, Y = v => 222 - v * 170;
    const pts = BOOM_CURVE.map(([y, v]) => [X(y), Y(v)]);
    let d = `M${pts[0][0].toFixed(1)},${pts[0][1].toFixed(1)}`;
    for (let i = 1; i < pts.length; i++) {           // smooth curve through the points (Catmull-Rom to Bezier)
      const p0 = pts[i - 2] || pts[i - 1], p1 = pts[i - 1], p2 = pts[i], p3 = pts[i + 1] || p2;
      const c1 = [p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6], c2 = [p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6];
      d += ` C${c1[0].toFixed(1)},${c1[1].toFixed(1)} ${c2[0].toFixed(1)},${c2[1].toFixed(1)} ${p2[0].toFixed(1)},${p2[1].toFixed(1)}`;
    }
    const winters = [[1974, 1980, 'First AI winter'], [1987, 1993, 'Second AI winter']].map(([a, b, t]) =>
      `<g class="p-blue"><rect x="${X(a)}" y="40" width="${X(b) - X(a)}" height="182" rx="4" style="fill:var(--ps);opacity:.9"/><text class="pt sm" x="${(X(a) + X(b)) / 2}" y="54" text-anchor="middle" style="font-weight:700">${t.split(' ')[0]}</text><text class="pt sm" x="${(X(a) + X(b)) / 2}" y="67" text-anchor="middle" style="font-weight:700">winter</text></g>`).join('');
    const eras = BOOM_ERAS.map(([a, b, t, c]) => `<g class="${c}"><rect class="pd" x="${X(a) + 1}" y="246" width="${X(Math.min(b, 2026)) - X(a) - 2}" height="8" rx="3"/><text class="pt sm" x="${(X(a) + X(Math.min(b, 2026))) / 2}" y="268" text-anchor="middle" style="font-weight:700">${t}</text></g>`).join('');
    const evs = BOOM_EVENTS.map(([y, t, dx, dy, anc]) => {
      const v = (() => { for (let k = 1; k < BOOM_CURVE.length; k++) if (BOOM_CURVE[k][0] >= y) { const [y0, v0] = BOOM_CURVE[k - 1], [y1, v1] = BOOM_CURVE[k]; return v0 + (v1 - v0) * (y - y0) / (y1 - y0); } return 1; })();
      return `<g class="ev" data-x="${X(y)}" data-dy="${dy}" style="opacity:0"><circle cx="${X(y)}" cy="${Y(v)}" r="5" style="fill:var(--surface);stroke:var(--ink);stroke-width:2"/><text x="${X(y) + dx}" y="${Y(v) + dy}" text-anchor="${anc}" class="ink sm" style="font-weight:700">${y} ${t}</text></g>`;
    }).join('');
    const ticks = [1950, 1960, 1970, 1980, 1990, 2000, 2010, 2020].map(y => `<line x1="${X(y)}" y1="222" x2="${X(y)}" y2="227" style="stroke:var(--ink-2)"/><text x="${X(y)}" y="238" text-anchor="middle" class="sm">${y}</text>`).join('');
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Booms and winters')}</b><span class="mini">an illustration of the pattern, not measured data</span></div>
      <div class="c1b-wrap">
        <div class="c1b-scroll"><svg class="fig big" viewBox="0 0 760 274" role="img" aria-label="A curve of enthusiasm and funding for AI from 1950 to today: rising in the 1960s, falling in the first winter (1974 to 1980), rising with expert systems, falling in the second winter (1987 to 1993), then climbing through machine learning, deep learning from 2012 and generative AI from 2022.">
          ${winters}
          <line x1="50" y1="222" x2="742" y2="222" style="stroke:var(--ink-2);stroke-width:1.4"/>${ticks}
          <text x="16" y="130" text-anchor="middle" class="sm" transform="rotate(-90 16 130)">enthusiasm and funding</text>
          <path class="bcurve" d="${d}" style="fill:none;stroke:var(--maroon-ink);stroke-width:3.4;stroke-linecap:round"/>
          ${evs}${eras}
        </svg></div>
        <div class="btns"><button class="btn" data-a="replay">Replay</button><span class="mini" style="align-self:center">Two winters followed promises that outran results.</span></div>
      </div>`;
    const path = el.querySelector('.bcurve'), L = path.getTotalLength(), ev = [...el.querySelectorAll('.ev')];
    // put each marker exactly on the drawn (smoothed) curve, and its label at the same offset from it
    const yAt = x => { let lo = 0, hi = L; for (let k = 0; k < 30; k++) { const m = (lo + hi) / 2; if (path.getPointAtLength(m).x < x) lo = m; else hi = m; } return path.getPointAtLength((lo + hi) / 2).y; };
    ev.forEach(g => { const y = yAt(+g.dataset.x); g.querySelector('circle').setAttribute('cy', y.toFixed(1)); g.querySelector('text').setAttribute('y', (y + +g.dataset.dy).toFixed(1)); });
    path.style.strokeDasharray = L;
    const A = animator(el, 5200, u => {
      path.style.strokeDashoffset = L * (1 - u);
      const xNow = 50 + u * 690;
      ev.forEach(g => { g.style.opacity = +g.dataset.x <= xNow + 1 ? 1 : 0; });
    });
    el.querySelector('[data-a=replay]').onclick = A.play;
    return { redraw() {}, onSlide() {}, destroy: A.destroy };
  };

  /* ====================================================================
     c1imagenet: winners' top-5 error by year
     ==================================================================== */
  // Russakovsky et al. 2015 (IJCV), Table 6: 2010-2014 winners; He et al. 2016 (ResNet): 3.57%; ILSVRC 2016 results: Trimps-Soushen 2.991%; Hu et al. 2018 (SENet): 2.251%.
  // Human: one trained annotator, 5.1% (Russakovsky et al. 2015, Section 6.4).
  const IMAGENET = [[2010, 28.2, 'NEC', 'p-slate'], [2011, 25.8, 'XRCE', 'p-slate'], [2012, 16.4, 'AlexNet', 'p-orange'], [2013, 11.7, 'Clarifai', 'p-teal'],
    [2014, 6.7, 'GoogLeNet', 'p-teal'], [2015, 3.57, 'ResNet', 'p-teal'], [2016, 2.99, 'Trimps-Soushen', 'p-teal'], [2017, 2.25, 'SENet', 'p-teal']];
  W.c1imagenet = function (el) {
    const n = IMAGENET.length, bw = 58, gap = 28, x0 = 70, Y = v => 220 - v / 30 * 180;
    const labY = v => Math.min(Y(v) - 7, Y(5.1) - 7);   // value labels sit above the human-estimate line, never on it
    const bars = IMAGENET.map(([yr, v, who, c], i) => {
      const x = x0 + i * (bw + gap);
      return `<g class="${c} bar" data-v="${v}" data-x="${x}"><rect class="pd" x="${x}" y="${Y(v)}" width="${bw}" height="${220 - Y(v)}" rx="4"/><text class="pt h vl" x="${x + bw / 2}" y="${labY(v)}" text-anchor="middle">${v}%</text><text class="ink sm" x="${x + bw / 2}" y="238" text-anchor="middle" style="font-weight:700">${yr}</text><text class="sm" x="${x + bw / 2}" y="253" text-anchor="middle">${who}</text></g>`;
    }).join('');
    const xr = x0 + n * (bw + gap) - gap + 6;
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'ImageNet error by year')}</b><span class="mini">winning entry each year · top-5 error, lower is better</span></div>
      <div class="c1b-wrap">
        <div class="c1b-scroll"><svg class="fig big" viewBox="0 0 760 262" role="img" aria-label="Winning top-5 error in the ImageNet challenge: 28.2 percent in 2010, 25.8 in 2011, 16.4 in 2012 with AlexNet, 11.7 in 2013, 6.7 in 2014, 3.57 in 2015, 2.99 in 2016 and 2.25 in 2017. A dashed line marks the human estimate of 5.1 percent.">
          ${[0, 10, 20, 30].map(v => `<line x1="${x0 - 8}" y1="${Y(v)}" x2="${xr}" y2="${Y(v)}" style="stroke:var(--line)"/><text x="${x0 - 14}" y="${Y(v) + 4}" text-anchor="end" class="sm">${v}%</text>`).join('')}
          ${bars}
          <g class="p-rose hum" style="opacity:0"><line class="ps" x1="${x0 - 8}" y1="${Y(5.1)}" x2="${xr}" y2="${Y(5.1)}" style="stroke-dasharray:7 5"/><line class="ps" x1="${xr - 200}" y1="34" x2="${xr - 170}" y2="34" style="stroke-dasharray:7 5"/><text class="pt h" x="${xr - 164}" y="39">human estimate, 5.1%</text></g>
          <g class="p-orange note" style="opacity:0"><text class="pt sm" x="${x0 + 2 * (bw + gap) - 2}" y="${Y(16.4) - 30}" style="font-weight:700">deep network on GPUs</text></g>
        </svg></div>
        <div class="btns"><button class="btn" data-a="replay">Replay</button><span class="mini" style="align-self:center">Before 2012, hand-designed features. From 2012, learned ones.</span></div>
      </div>`;
    const bars$ = [...el.querySelectorAll('.bar')], hum = el.querySelector('.hum'), note = el.querySelector('.note');
    const A = animator(el, 4200, u => {
      bars$.forEach((g, i) => {
        const v = +g.dataset.v, k = Math.max(0, Math.min(1, u * (n + 1.5) - i)), vv = v * (1 - Math.pow(1 - k, 3));
        const r = g.querySelector('rect'), t = g.querySelector('.vl');
        r.setAttribute('y', Y(vv)); r.setAttribute('height', 220 - Y(vv)); t.setAttribute('y', labY(vv)); t.style.opacity = k >= 1 ? 1 : 0;
      });
      note.style.opacity = u > 3.2 / (n + 1.5) ? 1 : 0;
      hum.style.opacity = u >= 1 ? 1 : 0;
    });
    el.querySelector('[data-a=replay]').onclick = A.play;
    return { redraw() {}, onSlide() {}, destroy: A.destroy };
  };
  /* ====================================================================
     c1million: time to one million users
     ==================================================================== */
  // Statista (K. Buchholz, 7 July 2023), https://www.statista.com/chart/29174/time-to-one-million-users/
  // Days use 30.4 days per month and 365 per year.
  const MILLION = [['Netflix', 1999, 3.5 * 365, '3.5 years', 'p-slate'], ['Dropbox', 2008, 7 * 30.4, '7 months', 'p-blue'], ['Spotify', 2008, 5 * 30.4, '5 months', 'p-green'],
    ['Instagram', 2010, 2.5 * 30.4, '2.5 months', 'p-purple'], ['ChatGPT', 2022, 5, '5 days', 'p-orange']];
  W.c1million = function (el) {
    const x0 = 150, x1 = 640, max = MILLION[0][2], X = d => x0 + d / max * (x1 - x0), rh = 40;
    const rows = MILLION.map(([n, yr, d, lab, c], i) => {
      const y = 22 + i * rh;
      return `<g class="${c} row" data-d="${d}"><text class="ink h" x="${x0 - 12}" y="${y + 18}" text-anchor="end">${n}</text><text class="sm" x="${x0 - 12}" y="${y + 32}" text-anchor="end">launched ${yr}</text><rect class="pd" x="${x0}" y="${y + 6}" width="${X(d) - x0}" height="22" rx="4"/><text class="pt h vl" x="${X(d) + 8}" y="${y + 22}">${lab}</text></g>`;
    }).join('');
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Time to one million users')}</b><span class="mini">Statista, 2023</span></div>
      <div class="c1b-wrap">
        <div class="c1b-scroll"><svg class="fig big" viewBox="0 0 760 236" role="img" aria-label="Time to reach one million users: Netflix 3.5 years, Dropbox 7 months, Spotify 5 months, Instagram 2.5 months, ChatGPT 5 days.">
          <line x1="${x0}" y1="18" x2="${x0}" y2="${22 + MILLION.length * rh}" style="stroke:var(--ink-2)"/>
          ${rows}
        </svg></div>
        <div class="btns"><button class="btn" data-a="replay">Replay</button><span class="mini" style="align-self:center">Bars are drawn to scale in days. ChatGPT's bar is a sliver.</span></div>
      </div>`;
    const R = [...el.querySelectorAll('.row')];
    const A = animator(el, 3600, u => {
      R.forEach((g, i) => {
        const d = +g.dataset.d, k = Math.max(0, Math.min(1, u * (R.length + 1) - i)), w = (X(d) - x0) * (1 - Math.pow(1 - k, 3));
        g.querySelector('rect').setAttribute('width', Math.max(0.0001, w));
        const t = g.querySelector('.vl'); t.setAttribute('x', x0 + w + 8); t.style.opacity = k >= 1 ? 1 : 0;
      });
    });
    el.querySelector('[data-a=replay]').onclick = A.play;
    return { redraw() {}, onSlide() {}, destroy: A.destroy };
  };
})();
