/* Chapter 13 simulations (section 13.5: tools, function calling, MCP and skills).
   c13eround    the tool-call round trip, message by message: user, your program, model, tool
                (two scenarios: one call, and a call that fails and is retried)
   c13econnect  N apps and M services: N x M custom connectors without a standard, N + M with MCP
   c13eskills   context budget for Agent Skills: load every skill in full, or only the metadata
                (progressive disclosure) plus the few skills a task uses
   Contract: Widgets.NAME(el, ctx) -> { redraw(), onSlide(), destroy() }.
   Every widget keeps a fixed height: all step texts and cards are stacked in one grid cell and
   only their visibility changes; the figures have fixed viewBoxes. Pure logic lives in W.c13elib
   so it can be tested with node. */
(function () {
  'use strict';
  const root = typeof window !== 'undefined' ? window : globalThis;
  const W = (root.Widgets = root.Widgets || {});
  let uid = 0;
  const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  /* ---------------- pure logic ---------------- */
  // Pieces of integration code to write: one per (app, service) pair without a standard,
  // one client per app plus one server per service with a shared protocol.
  function connectors(n, m) { return { custom: n * m, mcp: n + m, saved: n * m - (n + m) }; }
  // Context tokens for S installed skills, each with `meta` tokens of name + description and
  // `body` tokens of SKILL.md body, when the task uses `used` of them.
  function skillBudget(S, meta, body, used) {
    const all = S * (meta + body);
    const prog = S * meta + Math.min(used, S) * body;
    return { all, prog, ratio: prog > 0 ? all / prog : Infinity };
  }
  // Counts of model calls and tool runs among the first k + 1 steps of a scenario.
  function countsUpTo(steps, k) {
    let model = 0, tool = 0;
    for (let i = 0; i <= k && i < steps.length; i++) {
      if (steps[i].a === 'm2p') model++;
      if (steps[i].a === 'p2t') tool++;
    }
    return { model, tool };
  }

  /* The two round-trip scenarios. a: which arrow lights up (u2p user to program, p2m program to model,
     m2p model to program, p2t program runs the tool, p2u program to user). k: kind of card.
     The weather is made up. Block shapes follow the Claude Messages API (tool_use / tool_result). */
  const Q = 'What is the weather in Paris right now?';
  const REQ = `{
  "tools": [ { "name": "get_weather",
               "description": "Current weather in one city…",
               "input_schema": { … } } ],
  "messages": [
    { "role": "user",
      "content": "${Q}" }
  ]
}`;
  const use = (id, city) => `{
  "stop_reason": "tool_use",
  "content": [
    { "type": "tool_use",
      "id": "${id}",
      "name": "get_weather",
      "input": { "city": "${city}" } }
  ]
}`;
  const res = (id, text, err) => `{
  "role": "user",
  "content": [
    { "type": "tool_result",
      "tool_use_id": "${id}",${err ? '\n      "is_error": true,' : ''}
      "content": "${text}" }
  ]
}`;
  const ANSWER = 'It is 9 °C with light rain in Paris.';
  const FINAL = `{
  "stop_reason": "end_turn",
  "content": [
    { "type": "text",
      "text": "${ANSWER}" }
  ]
}`;
  const SCEN = {
    one: [
      { a: 'u2p', k: 'say', c: 'p-slate', who: 'User → your program', body: Q, cap: 'The user asks. Your program, not the user, talks to the model.' },
      { a: 'p2m', k: 'json', c: 'p-teal', who: 'Your program → model', body: REQ, cap: 'Your program sends the conversation and the tool definitions. To the model, the tool is only this text.' },
      { a: 'm2p', k: 'json', c: 'p-purple', who: 'Model → your program', body: use('toolu_01', 'Paris'), cap: 'The model stops with stop_reason "tool_use". The tool_use block is a request, not an action.' },
      { a: 'p2t', k: 'code', c: 'p-gold', who: 'Your program runs the tool', body: 'get_weather(city="Paris")\n\n→ "9 °C, light rain"', cap: 'Your code checks the arguments and runs the function. Only here does anything happen in the world.' },
      { a: 'p2m', k: 'json', c: 'p-teal', who: 'Your program → model', body: res('toolu_01', '9 °C, light rain'), cap: 'The result goes back in a tool_result block, matched to the call by its id, with the whole history.' },
      { a: 'm2p', k: 'json', c: 'p-purple', who: 'Model → your program', body: FINAL, cap: 'With the result in its context, the model writes the answer and stops with "end_turn".' },
      { a: 'p2u', k: 'say', c: 'p-green', who: 'Your program → user', body: ANSWER, cap: 'Two calls to the model and one tool run. The model never touched the weather service.' }
    ],
    fail: [
      { a: 'u2p', k: 'say', c: 'p-slate', who: 'User → your program', body: Q, cap: 'The same question as before.' },
      { a: 'p2m', k: 'json', c: 'p-teal', who: 'Your program → model', body: REQ, cap: 'The same request: the conversation plus the tool definitions.' },
      { a: 'm2p', k: 'json', c: 'p-purple', who: 'Model → your program', body: use('toolu_01', 'Paris, France'), cap: 'This time the model adds the country, which the tool does not accept.' },
      { a: 'p2t', k: 'code', c: 'p-rose', who: 'Your program runs the tool', body: 'get_weather(city="Paris, France")\n\n→ error: unknown city "Paris, France"', cap: 'The tool fails. Your program catches the error instead of crashing.' },
      { a: 'p2m', k: 'json', c: 'p-rose', who: 'Your program → model', body: res('toolu_01', 'Unknown city. Use the name only, e.g. Paris.', true), cap: 'The error goes back as a result with is_error: true and a message that says how to fix the call.' },
      { a: 'm2p', k: 'json', c: 'p-purple', who: 'Model → your program', body: use('toolu_02', 'Paris'), cap: 'The model reads the message and calls again, with a new id and a corrected argument.' },
      { a: 'p2t', k: 'code', c: 'p-gold', who: 'Your program runs the tool', body: 'get_weather(city="Paris")\n\n→ "9 °C, light rain"', cap: 'This call succeeds.' },
      { a: 'p2m', k: 'json', c: 'p-teal', who: 'Your program → model', body: res('toolu_02', '9 °C, light rain'), cap: 'The result answers toolu_02, the second call.' },
      { a: 'm2p', k: 'json', c: 'p-purple', who: 'Model → your program', body: FINAL, cap: 'Now the model can answer.' },
      { a: 'p2u', k: 'say', c: 'p-green', who: 'Your program → user', body: ANSWER, cap: 'Three model calls and two tool runs. The error was a result the model could read and fix.' }
    ]
  };
  W.c13elib = { connectors, skillBudget, countsUpTo, SCEN };
  if (typeof document === 'undefined') return;

  const reduced = () => (root.GD && root.GD.reducedMotion) ? root.GD.reducedMotion() : false;
  const fmt = n => Math.round(n).toLocaleString('en-US');

  if (!document.getElementById('c13e-style')) {
    const st = document.createElement('style'); st.id = 'c13e-style';
    st.textContent = `
.c13e-wrap { padding: .8em .9em; display: grid; gap: .65em; container-type: inline-size; }
.c13e-seg { display: inline-flex; border: 1px solid var(--line); border-radius: 8px; overflow: hidden; }
.c13e-seg button { font: 600 .8em var(--ui); padding: .4em .75em; border: 0; background: var(--surface); color: var(--ink); cursor: pointer; }
.c13e-seg button.on { background: var(--p-blue); color: var(--surface); }
.c13e-rt { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1.15fr); gap: .9em; align-items: start; }
@container (max-width: 600px) { .c13e-rt { grid-template-columns: minmax(0, 1fr); } }
.c13e-rt svg { width: 100%; height: auto; display: block; max-height: 12em; }
.c13e-rt .nd rect { fill: var(--ps); stroke: var(--pc); stroke-width: 1.6; }
.c13e-rt .nd text { font: 700 13px var(--ui); fill: var(--ink); }
.c13e-rt .nd text.s { font: 500 10.5px var(--ui); fill: var(--ink-2); }
.c13e-rt .nd.on rect { stroke-width: 3.6; }
.c13e-rt .ar { fill: none; stroke: var(--line); stroke-width: 2.2; }
.c13e-rt .ar.on { stroke: var(--pc); stroke-width: 3.6; }
.c13e-rt .metrics { margin-top: .5em; }
.c13e-stack { display: grid; }
.c13e-stack > * { grid-area: 1 / 1; visibility: hidden; }
.c13e-stack > .on { visibility: visible; }
.c13e-card { border: 1.5px solid var(--pc); border-left-width: 5px; background: var(--ps); border-radius: 8px; padding: .45em .65em .55em; min-width: 0; }
.c13e-card .who { display: block; font: 700 .7em var(--ui); letter-spacing: .08em; text-transform: uppercase; color: var(--pc); margin-bottom: .25em; }
.c13e-card pre { margin: 0; font: 400 .74em/1.42 var(--mono); color: var(--ink); white-space: pre-wrap; word-break: break-word; }
.c13e-card .say { font: 500 .95em/1.45 var(--ui); color: var(--ink); background: var(--surface); border-radius: 12px; padding: .45em .7em; display: inline-block; }
.c13e-card pre .k { color: var(--p-blue); } .c13e-card pre .s { color: var(--p-teal); } .c13e-card pre .n { color: var(--p-orange); font-weight: 700; }
.c13e-cap { font: 400 .86em/1.45 var(--ui); background: var(--sunk); border-radius: 8px; padding: .5em .7em; }
.c13e-cap b { color: var(--ink); }
.c13e-row { display: flex; flex-wrap: wrap; gap: .5em 1em; align-items: center; justify-content: space-between; }
.c13e-prog { font: 600 .8em var(--ui); color: var(--ink-2); }
.c13e-cn svg, .c13e-sk svg { width: 100%; height: auto; display: block; }
.c13e-cn svg { max-height: 17em; }
.c13e-sk svg { max-height: 12em; }
.c13e-cn .ln { stroke-width: 1.3; opacity: .55; }
.c13e-cn text, .c13e-sk text { font: 600 11px var(--ui); fill: var(--ink-2); }
.c13e-cn text.h, .c13e-sk text.h { font: 700 13px var(--ui); fill: var(--ink); }
.c13e-cn text.nm { font: 600 10px var(--ui); fill: var(--ink); }
.c13e-legend { display: flex; gap: .4em 1em; flex-wrap: wrap; font: 600 .78em var(--ui); color: var(--ink-2); }
.c13e-legend i { display: inline-block; width: .9em; height: .9em; border-radius: 3px; vertical-align: -.12em; margin-right: .35em; }
.c13e-msg { font: 400 .84em/1.45 var(--ui); background: var(--sunk); border-radius: 8px; padding: .5em .7em; min-height: 4.4em; }
.c13e-msg b { color: var(--ink); }`;
    document.head.appendChild(st);
  }

  // Light JSON colouring for the cards: keys, strings, numbers and literals.
  function colorJSON(src) {
    return esc(src).replace(/(&quot;(?:[^&]|&(?!quot;))*?&quot;)(\s*:)?|\b(true|false|null)\b|(-?\b\d+(?:\.\d+)?\b)/g,
      (m, str, colon, lit, num) => {
        if (str) return colon ? `<span class="k">${str}</span>${colon}` : `<span class="s">${str}</span>`;
        if (lit) return `<span class="n">${lit}</span>`;
        if (num) return `<span class="n">${num}</span>`;
        return m;
      });
  }
  W.c13elib.colorJSON = colorJSON;

  /* ====================================================================
     c13eround: the round trip, one message at a time
     ==================================================================== */
  W.c13eround = function (el) {
    const id = 'c13er' + (++uid);
    const mk = id + '-ar';
    const N = {
      user: { x: 6, y: 18, w: 92, h: 56, t: 'User', s: 'asks, reads', c: 'p-slate' },
      prog: { x: 134, y: 18, w: 112, h: 56, t: 'Your program', s: 'runs the loop', c: 'p-teal' },
      model: { x: 282, y: 18, w: 92, h: 56, t: 'Model', s: 'behind an API', c: 'p-purple' },
      tool: { x: 134, y: 140, w: 112, h: 52, t: 'get_weather', s: 'your function', c: 'p-gold' }
    };
    const A = { u2p: 'M98,38 L132,38', p2u: 'M132,56 L98,56', p2m: 'M246,38 L280,38', m2p: 'M280,56 L246,56', p2t: 'M178,74 L178,138', t2p: 'M202,138 L202,74' };
    const ACT = { u2p: ['user', 'prog'], p2u: ['prog', 'user'], p2m: ['prog', 'model'], m2p: ['model', 'prog'], p2t: ['prog', 'tool'] };
    const nodes = Object.entries(N).map(([k, v]) => `<g class="nd ${v.c}" data-n="${k}"><rect x="${v.x}" y="${v.y}" width="${v.w}" height="${v.h}" rx="10"/><text x="${v.x + v.w / 2}" y="${v.y + v.h / 2 - 1}" text-anchor="middle">${v.t}</text><text class="s" x="${v.x + v.w / 2}" y="${v.y + v.h / 2 + 15}" text-anchor="middle">${v.s}</text></g>`).join('');
    const arrows = Object.entries(A).map(([k, d]) => `<path class="ar" data-a="${k}" d="${d}" marker-end="url(#${mk})"/>`).join('');
    const card = s => `<div class="c13e-card ${s.c}"><span class="who">${esc(s.who)}</span>${s.k === 'say' ? `<span class="say">${esc(s.body)}</span>` : s.k === 'code' ? `<pre>${esc(s.body)}</pre>` : `<pre>${colorJSON(s.body)}</pre>`}</div>`;
    const all = [];
    Object.entries(SCEN).forEach(([sk, steps]) => steps.forEach((s, i) => all.push({ sk, i, s })));
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'The round trip')}</b><span class="c13e-seg" role="group" aria-label="Scenario"><button class="on" data-s="one">One call</button><button data-s="fail">A call that fails</button></span></div>
      <div class="c13e-wrap">
        <div class="c13e-rt">
          <div>
            <svg viewBox="0 0 380 200" role="img" aria-label="Four boxes: the user, your program, the model behind its API, and the get_weather function. Arrows light up as each message travels.">
              <defs><marker id="${mk}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" style="fill:var(--ink-2)"/></marker></defs>
              ${arrows}${nodes}
              <text x="214" y="112" style="font:600 10.5px var(--ui);fill:var(--ink-2)">runs it, reads the result</text>
            </svg>
            <div class="metrics"><div><b data-m="model">0</b><span>model calls</span></div><div><b data-m="tool">0</b><span>tool runs</span></div><div><b data-m="step">1</b><span>step</span></div></div>
          </div>
          <div class="c13e-stack" data-cards>${all.map(o => `<div data-k="${o.sk}-${o.i}">${card(o.s)}</div>`).join('')}</div>
        </div>
        <div class="c13e-stack c13e-cap" data-caps>${all.map(o => `<div data-k="${o.sk}-${o.i}"><b>${esc(o.s.who)}.</b> ${esc(o.s.cap)}</div>`).join('')}</div>
        <div class="c13e-row">
          <div class="btns"><button class="btn" data-b="reset">Reset</button><button class="btn" data-b="back">Back</button><button class="btn primary" data-b="next">Next</button><button class="btn" data-b="play">Play</button></div>
          <span class="c13e-prog c13e-stack"><span data-p="0" class="on">Press Next to send the first message.</span><span data-p="1">Press Next for the next message.</span><span data-p="2">Done. Reset, or try the other scenario.</span></span>
        </div>
      </div>`;
    const $ = s => el.querySelector(s);
    let sc = 'one', cur = 0, timer = 0;
    function show(i) {
      const steps = SCEN[sc];
      cur = Math.max(0, Math.min(steps.length - 1, i));
      const s = steps[cur], key = sc + '-' + cur;
      el.querySelectorAll('[data-cards] > div, [data-caps] > div').forEach(d => d.classList.toggle('on', d.dataset.k === key));
      const act = ACT[s.a] || [];
      el.querySelectorAll('.nd').forEach(g => g.classList.toggle('on', act.includes(g.dataset.n)));
      el.querySelectorAll('.ar').forEach(p => {
        const on = p.dataset.a === s.a || (s.a === 'p2t' && p.dataset.a === 't2p');
        p.setAttribute('class', 'ar' + (on ? ' on ' + s.c : ''));
      });
      const c = countsUpTo(steps, cur);
      $('[data-m=model]').textContent = c.model; $('[data-m=tool]').textContent = c.tool; $('[data-m=step]').textContent = (cur + 1) + ' of ' + steps.length;
      const p = cur === 0 ? '0' : cur === steps.length - 1 ? '2' : '1';
      el.querySelectorAll('[data-p]').forEach(x => x.classList.toggle('on', x.dataset.p === p));
      $('[data-b=next]').disabled = cur >= steps.length - 1;
      $('[data-b=back]').disabled = cur <= 0;
    }
    function stop() { clearInterval(timer); timer = 0; $('[data-b=play]').textContent = 'Play'; }
    function play() {
      if (timer) { stop(); return; }
      const steps = SCEN[sc];
      if (reduced()) { show(steps.length - 1); return; }
      if (cur >= steps.length - 1) show(0);
      $('[data-b=play]').textContent = 'Pause';
      timer = setInterval(() => {
        if (!el.offsetParent) { stop(); return; }
        if (cur >= SCEN[sc].length - 1) stop(); else show(cur + 1);
      }, 2400);
    }
    $('[data-b=reset]').onclick = () => { stop(); show(0); };
    $('[data-b=back]').onclick = () => { stop(); show(cur - 1); };
    $('[data-b=next]').onclick = () => { stop(); show(cur + 1); };
    $('[data-b=play]').onclick = play;
    el.querySelectorAll('[data-s]').forEach(b => b.addEventListener('click', () => {
      stop(); sc = b.dataset.s; el.querySelectorAll('[data-s]').forEach(x => x.classList.toggle('on', x === b)); show(0);
    }));
    show(0);
    return { redraw() {}, onSlide() {}, destroy() { stop(); } };
  };

  /* ====================================================================
     c13econnect: N x M connectors, or N + M with a shared protocol
     ==================================================================== */
  const APPS = ['Chat app', 'Code editor', 'Agent', 'Voice app', 'Notebook', 'Browser', 'Spreadsheet', 'Phone app'];
  const SERV = ['Files', 'Calendar', 'Email', 'Database', 'Code repo', 'Web search', 'Tickets', 'Maps', 'Docs', 'Payments'];
  W.c13econnect = function (el) {
    const id = 'c13ec' + (++uid);
    let n = 4, m = 6;
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Connectors')}</b><span class="mini">pieces of integration code to write and maintain</span></div>
      <div class="bench-b">
        <div class="panel c13e-cn"><svg viewBox="0 0 640 300" role="img" aria-label="Left: every app wired to every service by its own connector. Right: every app and every service connects once to a shared protocol."></svg></div>
        <div class="panel">
          <div class="ctl"><div class="r"><label for="${id}-n">AI applications, N</label><output id="${id}-no">4</output></div>
            <input type="range" id="${id}-n" min="1" max="8" step="1" value="4"></div>
          <div class="ctl"><div class="r"><label for="${id}-m">Services and data sources, M</label><output id="${id}-mo">6</output></div>
            <input type="range" id="${id}-m" min="1" max="10" step="1" value="6"></div>
          <div class="metrics"><div><b data-m="c">24</b><span>custom: N × M</span></div><div><b data-m="p">10</b><span>with MCP: N + M</span></div><div><b data-m="s">14</b><span>fewer to write</span></div></div>
          <div class="c13e-msg" data-m="msg"></div>
        </div>
      </div>`;
    const svg = el.querySelector('svg'), $ = s => el.querySelector(s);
    const ys = (k, top, bot) => k === 1 ? [(top + bot) / 2] : Array.from({ length: k }, (_, i) => top + i * (bot - top) / (k - 1));
    const node = (x, y, label, cls, w) => `<g class="${cls}"><rect x="${x - w / 2}" y="${y - 10}" width="${w}" height="20" rx="6" style="fill:var(--ps);stroke:var(--pc);stroke-width:1.4"/><text class="nm" x="${x}" y="${y + 3.6}" text-anchor="middle">${label}</text></g>`;
    function draw() {
      const c = connectors(n, m);
      const top = 62, bot = 286;
      const ay = ys(n, top, bot), sy = ys(m, top, bot);
      let s = `<text class="h" x="160" y="18" text-anchor="middle">Without a standard</text><text x="160" y="36" text-anchor="middle">one custom connector per pair: ${c.custom}</text>`;
      s += `<text class="h" x="480" y="18" text-anchor="middle">With MCP</text><text x="480" y="36" text-anchor="middle">one client per app, one server per service: ${c.mcp}</text>`;
      s += `<line x1="320" y1="48" x2="320" y2="294" style="stroke:var(--line);stroke-width:1.2"/>`;
      ay.forEach(a => sy.forEach(b => { s += `<line class="ln" x1="88" y1="${a}" x2="234" y2="${b}" style="stroke:var(--p-rose)"/>`; }));
      ay.forEach((a, i) => { s += node(48, a, APPS[i], 'p-blue', 80); });
      sy.forEach((b, j) => { s += node(272, b, SERV[j], 'p-green', 76); });
      const hx = 480, hy = (top + bot) / 2;
      ay.forEach(a => { s += `<line class="ln" x1="408" y1="${a}" x2="${hx - 24}" y2="${hy}" style="stroke:var(--p-teal);opacity:.85"/>`; });
      sy.forEach(b => { s += `<line class="ln" x1="${hx + 24}" y1="${hy}" x2="558" y2="${b}" style="stroke:var(--p-teal);opacity:.85"/>`; });
      ay.forEach((a, i) => { s += node(368, a, APPS[i], 'p-blue', 80); });
      sy.forEach((b, j) => { s += node(596, b, SERV[j], 'p-green', 76); });
      s += `<g class="p-teal"><rect x="${hx - 24}" y="${hy - 26}" width="48" height="52" rx="10" style="fill:var(--ps);stroke:var(--pc);stroke-width:2.2"/><text class="h" x="${hx}" y="${hy + 4.5}" text-anchor="middle" style="fill:var(--pc)">MCP</text></g>`;
      svg.innerHTML = s;
      $('[data-m=c]').textContent = c.custom; $('[data-m=p]').textContent = c.mcp;
      $('[data-m=s]').textContent = c.saved > 0 ? c.saved : 'none';
      $('[data-m=msg]').innerHTML = c.saved > 0
        ? `Add one more service: <b>${n} new connector${n > 1 ? 's' : ''}</b> without a standard, <b>one MCP server</b> with it. Add one more app: <b>${m}</b> new connector${m > 1 ? 's' : ''}, or <b>one MCP client</b>.`
        : `With this few apps or services the standard saves nothing yet (${c.custom} against ${c.mcp}). Its value grows with N × M.`;
    }
    $('#' + id + '-n').addEventListener('input', e => { n = +e.target.value; $('#' + id + '-no').textContent = n; draw(); });
    $('#' + id + '-m').addEventListener('input', e => { m = +e.target.value; $('#' + id + '-mo').textContent = m; draw(); });
    draw();
    return { redraw: draw, onSlide() { draw(); }, destroy() {} };
  };

  /* ====================================================================
     c13eskills: what fills the context window
     ==================================================================== */
  W.c13eskills = function (el) {
    const id = 'c13es' + (++uid);
    const META = 100, WIN = 200000;
    let S = 50, B = 4000, U = 2;
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Skills and the context window')}</b><span class="mini">about ${META} tokens of metadata per skill · a ${fmt(WIN)}-token window in this example</span></div>
      <div class="bench-b">
        <div class="panel c13e-sk"><svg viewBox="0 0 600 190" role="img" aria-label="Two bars against the context window: loading every skill in full, and loading only the metadata plus the skills the task uses."></svg>
          <div class="c13e-legend"><span><i style="background:var(--p-blue)"></i>names and descriptions</span><span><i style="background:var(--p-purple)"></i>SKILL.md bodies</span><span><i style="background:var(--p-rose)"></i>past the window</span></div>
        </div>
        <div class="panel">
          <div class="ctl"><div class="r"><label for="${id}-s">Skills installed</label><output id="${id}-so">50</output></div>
            <input type="range" id="${id}-s" min="1" max="100" step="1" value="50"></div>
          <div class="ctl"><div class="r"><label for="${id}-b">Tokens in each SKILL.md body</label><output id="${id}-bo">4,000</output></div>
            <input type="range" id="${id}-b" min="500" max="10000" step="500" value="4000"></div>
          <div class="ctl"><div class="r"><label for="${id}-u">Skills this task uses</label><output id="${id}-uo">2</output></div>
            <input type="range" id="${id}-u" min="0" max="5" step="1" value="2"></div>
          <div class="metrics"><div><b data-m="all">-</b><span>load everything</span></div><div><b data-m="prog">-</b><span>progressive</span></div><div><b data-m="r">-</b><span>times smaller</span></div></div>
          <div class="c13e-msg" data-m="msg"></div>
        </div>
      </div>`;
    const svg = el.querySelector('svg'), $ = s => el.querySelector(s);
    function draw() {
      const b = skillBudget(S, META, B, U);
      const xmax = Math.max(WIN * 1.15, b.all * 1.04), x0 = 150, x1 = 585, X = v => x0 + (x1 - x0) * v / xmax;
      const bar = (y, parts, label, sub) => {
        let s = `<text class="h" x="${x0 - 10}" y="${y + 15}" text-anchor="end">${label}</text><text x="${x0 - 10}" y="${y + 31}" text-anchor="end">${sub}</text>`;
        let acc = 0;
        parts.forEach(([v, col]) => {
          if (v <= 0) return;
          const inWin = Math.max(0, Math.min(v, WIN - acc)), over = v - inWin;
          if (inWin > 0) s += `<rect x="${X(acc)}" y="${y}" width="${Math.max(1, X(acc + inWin) - X(acc))}" height="36" style="fill:var(${col})"/>`;
          if (over > 0) s += `<rect x="${X(acc + inWin)}" y="${y}" width="${Math.max(1, X(acc + v) - X(acc + inWin))}" height="36" style="fill:var(--p-rose)"/>`;
          acc += v;
        });
        return s;
      };
      let s = bar(24, [[S * META, '--p-blue'], [S * B, '--p-purple']], 'Load everything', fmt(b.all) + ' tokens');
      s += bar(96, [[S * META, '--p-blue'], [Math.min(U, S) * B, '--p-purple']], 'Progressive', fmt(b.prog) + ' tokens');
      const wx = X(WIN);
      s += `<line x1="${x0}" y1="150" x2="${x1}" y2="150" style="stroke:var(--line);stroke-width:1.2"/><text x="${x0}" y="168" text-anchor="middle">0</text>`;
      s += `<line x1="${wx}" y1="12" x2="${wx}" y2="150" style="stroke:var(--ink);stroke-width:2;stroke-dasharray:6 4"/><text x="${Math.min(wx, 520)}" y="168" text-anchor="middle" style="fill:var(--ink)">window: ${fmt(WIN)}</text>`;
      svg.innerHTML = s;
      $('[data-m=all]').textContent = fmt(b.all); $('[data-m=prog]').textContent = fmt(b.prog);
      $('[data-m=r]').textContent = b.ratio === Infinity ? '-' : b.ratio.toFixed(1) + '×';
      const share = 100 * b.prog / WIN;
      $('[data-m=msg]').innerHTML = (b.all > WIN
        ? `Loading every skill in full needs <b>${fmt(b.all)}</b> tokens: it does not fit in the window. `
        : `Loading every skill in full fills <b>${(100 * b.all / WIN).toFixed(0)}%</b> of the window before the task starts. `)
        + `With progressive disclosure the skills take <b>${share < 1 ? share.toFixed(1) : share.toFixed(0)}%</b>, and the rest is left for the task.`;
    }
    const bind = (k, setter, f) => $('#' + id + '-' + k).addEventListener('input', e => { setter(+e.target.value); $('#' + id + '-' + k + 'o').textContent = f(+e.target.value); draw(); });
    bind('s', v => { S = v; }, String); bind('b', v => { B = v; }, fmt); bind('u', v => { U = v; }, String);
    draw();
    return { redraw: draw, onSlide() { draw(); }, destroy() {} };
  };
})();
