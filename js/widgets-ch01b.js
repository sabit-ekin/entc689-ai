/* Chapter 1 animations and figures (second file).
   c1gpu      CPU vs GPU: the same pile of tasks on a few fast cores or many simple ones
   c1agent    an agent loop, step by step: goal, model, tool calls, results, answer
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
html.slides .c1-trace { max-height: 9.5em; }`;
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
      if (lis[cur]) { const box = lis[cur].parentElement; box.scrollTop = Math.max(0, lis[cur].offsetTop - box.offsetTop - box.clientHeight + lis[cur].offsetHeight + 6); }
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
})();
