/* Chapter 11 (Transformers and large language models), eleventh widget file: Section 11.11 (reasoning models).
   c11lib11   the arithmetic behind the widgets, also run by tools/figures/fig1111.py (with node) to check its numbers:
              groupAdv   GRPO's group-relative advantage, (r - mean) / std over one group (population std; 0 when all rewards agree);
              passAtK    the unbiased pass@k estimate 1 - C(n-c, k) / C(n, k) from n samples with c correct;
              STRATS, DIFFS, P0  the toy policy of c11grpo: four ways to answer, each with a length and a chance of being right;
              trainGRPO  a seeded toy run of GRPO on that policy (policy-gradient steps on four logits, no clipping, no KL);
              THINK      the token streams of the c11think animation; budget  time and memory of thinking (uses c11lib10).
   c11think   an animation: answering at once against writing the steps first; every new token is one pass through the model.
   c11grpo    a toy GRPO run: sample a group, score it, compare each answer with the group, shift the policy; group size and difficulty.
   c11budget  the cost of thinking: thinking tokens per answer and answers in parallel, for a model and a chip of Section 11.10.
   Contract: Widgets.NAME(el, ctx) -> { redraw(), onSlide?(), destroy?() }. Fixed height in every state. */
(function () {
  'use strict';
  const root = typeof window !== 'undefined' ? window : globalThis;
  const W = (root.Widgets = root.Widgets || {});
  let uid = 0;
  const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  function rng(seed) {
    let a = seed >>> 0;
    return () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  }

  /* ---------------- GRPO's group advantage and pass@k ---------------- */
  function groupAdv(r) {
    const G = r.length, mean = r.reduce((s, v) => s + v, 0) / G;
    const std = Math.sqrt(r.reduce((s, v) => s + (v - mean) * (v - mean), 0) / G);
    return { mean, std, adv: r.map(v => (std > 0 ? (v - mean) / std : 0)) };
  }
  function passAtK(n, c, k) {
    if (n - c < k) return 1;
    let q = 1;
    for (let i = n - c + 1; i <= n; i++) q *= 1 - k / i;
    return 1 - q;
  }

  /* ---------------- the toy policy of c11grpo ---------------- */
  // four ways to answer a math question: tokens written and chance of a right answer (made-up numbers for a toy)
  const STRATS = [
    { key: 'once', name: 'answer at once', short: 'at once', len: 10, p: 0.15, col: 'slate' },
    { key: 'few', name: 'a few steps', short: 'few steps', len: 150, p: 0.35, col: 'blue' },
    { key: 'steps', name: 'step by step', short: 'step by step', len: 500, p: 0.55, col: 'teal' },
    { key: 'check', name: 'steps, then check', short: '+ check', len: 1000, p: 0.85, col: 'purple' }
  ];
  // harder questions lower every chance: p -> p^k
  const DIFFS = [{ key: 'easy', name: 'easy', k: 0.5 }, { key: 'medium', name: 'medium', k: 1 }, { key: 'hard', name: 'hard', k: 3 }];
  const P0 = [0.65, 0.2, 0.1, 0.05];                          // the base model mostly answers at once
  const softmax = z => { const m = Math.max(...z), e = z.map(v => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0); return e.map(v => v / s); };
  function trainGRPO(opt) {
    const G = opt.G, k = DIFFS[opt.diff].k, steps = opt.steps || 200, lr = opt.lr || 0.3, u = rng(opt.seed || 7);
    const pr = STRATS.map(s => Math.pow(s.p, k));
    let z = P0.map(Math.log);
    const hist = [];
    let flat = 0;
    const snap = (pi, group) => ({ pi, acc: pi.reduce((s, v, i) => s + v * pr[i], 0), len: pi.reduce((s, v, i) => s + v * STRATS[i].len, 0), group, flat });
    hist.push(snap(softmax(z), null));
    for (let t = 1; t <= steps; t++) {
      const pi = softmax(z), a = [], r = [];
      for (let g = 0; g < G; g++) {
        let x = u(), j = 0; while (j < pi.length - 1 && x >= pi[j]) { x -= pi[j]; j++; }
        a.push(j); r.push(u() < pr[j] ? 1 : 0);
      }
      const ga = groupAdv(r);
      if (ga.std === 0) flat++;
      // policy gradient on the logits: grad log pi(a) = onehot(a) - pi, weighted by the advantage, averaged over the group
      const grad = pi.map(() => 0);
      a.forEach((j, g) => { pi.forEach((p, i) => { grad[i] += ga.adv[g] * ((i === j ? 1 : 0) - p) / G; }); });
      z = z.map((v, i) => v + lr * grad[i]);
      hist.push(snap(softmax(z), { a, r, adv: ga.adv, mean: ga.mean, std: ga.std }));
    }
    return { hist, pr };
  }

  /* ---------------- the c11think token streams ---------------- */
  const THINK = {
    prompt: '47 × 36 =',
    once: ['1692'],
    steps: ['47', '×', '30', '=', '1410', '47', '×', '6', '=', '282', '1410', '+', '282', '=', '1692', '1692'],
    reads: [4, 9]                                               // the last token attends back to 1410 and 282
  };

  /* ---------------- the cost of thinking (uses c11lib10 of Section 11.10) ---------------- */
  // prompt and final-answer lengths in tokens; T thinking tokens per answer; N answers sampled in parallel as one batch.
  // Time: every decoding step reads the weights once and the KV cache of every answer (lower bound, as in 11.10).
  const PROMPT = 200, ANSWER = 200;
  function budget(m, d, bits, T, N) {
    const L10 = W.c11lib10, steps = T + ANSWER, kvt = L10.kvPerToken(m, 16), w = L10.weightBytes(m.P, bits);
    const bytesRead = steps * w + N * kvt * (steps * PROMPT + steps * (steps + 1) / 2);
    const time = bytesRead / (d.bw * L10.GB);
    const mem = w + N * kvt * (PROMPT + steps);
    return { steps, time, mem, w, kv: mem - w, tokens: N * steps };
  }

  W.c11lib11 = { rng, groupAdv, passAtK, STRATS, DIFFS, P0, softmax, trainGRPO, THINK, PROMPT, ANSWER, budget };
  if (typeof document === 'undefined') return;

  const G = () => root.GD;
  const reduced = () => (G() && G().reducedMotion) ? G().reducedMotion() : false;
  const pal = n => `--pc:var(--p-${n});--ps:var(--p-${n}-soft)`;
  const visible = el => el.isConnected && el.getClientRects().length > 0;
  function whenSeen(el, cb) {
    if (!('IntersectionObserver' in root)) { cb(); return { disconnect() {} }; }
    const io = new IntersectionObserver(es => { if (es.some(e => e.isIntersecting)) { io.disconnect(); cb(); } }, { threshold: 0.35 });
    io.observe(el); return io;
  }

  if (!document.getElementById('c11k-style')) {
    const st = document.createElement('style'); st.id = 'c11k-style';
    st.textContent = `
.c11-k.bench-b { grid-template-columns: minmax(0, 1.9fr) minmax(0, 1fr); align-items: start; }
.c11-k svg { width: 100%; height: auto; display: block; max-height: 19em; }
.c11-k .panel { display: grid; gap: .55em; }
.c11-k .metrics { margin: 0; }
.c11-k .metrics b { display: block; white-space: nowrap; overflow: hidden; }
.c11-k .say { font: 400 .82em/1.45 var(--ui); background: var(--sunk); border-radius: 8px; padding: .45em .7em; overflow: hidden; height: 4.6em; }
.c11-k .say b { color: var(--ink); }
.c11-k text { font: 600 12px var(--ui); fill: var(--ink-2); }
.c11-k text.ink { fill: var(--ink); }
.c11-k text.sm { font-size: 11px; font-weight: 500; }
.c11-k .pf { fill: var(--ps); stroke: var(--pc); stroke-width: 1.4; }
.c11-k .ps { stroke: var(--pc); fill: none; }
.c11-k .pd { fill: var(--pc); }
.c11-k .pt { fill: var(--pc); }
.c11-k select { font: inherit; font-size: .9em; padding: .2em .4em; border-radius: 6px; border: 1px solid var(--line); background: var(--surface); color: var(--ink); max-width: 100%; }
.c11-k .sel { display: grid; grid-template-columns: auto minmax(0, 1fr); gap: .35em .6em; align-items: center; font: 500 .85em var(--ui); }
.c11-thk.bench-b { grid-template-columns: minmax(0, 1fr); }
.c11-thk .panel { grid-template-columns: auto minmax(0, 1fr); align-items: center; }
.c11-thk .say { height: 3.2em; }
@container (max-width: 860px) { .c11-k.bench-b { grid-template-columns: minmax(0, 1fr); } }
@media (max-width: 640px) { .c11-k .say { height: 7.2em; } .c11-thk .panel { grid-template-columns: minmax(0, 1fr); } .c11-thk .say { height: 5.9em; } }
`;
    document.head.appendChild(st);
  }
  const L = W.c11lib11;
  const ctl = (n, id, label, max, val) => `<div class="ctl"><div class="r"><label for="${id}${n}">${label}</label><output id="${id}o${n}"></output></div><input type="range" id="${id}${n}" min="0" max="${max}" step="1" value="${val}"></div>`;

  /* ====================================================================
     c11think: answer at once against think first (animation)
     ==================================================================== */
  W.c11think = function (el) {
    const n = ++uid, T = L.THINK, R = T.steps.length, DT = 0.42, LAY = 4;
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Thinking adds passes')}</b><span class="mini">each new token is one pass through the whole model (the small stack above it stands for its layers)</span></div>
      <div class="bench-b c11-k c11-thk">
        <div><svg viewBox="0 0 720 276" role="img" aria-labelledby="c11thk-d${n}"><desc id="c11thk-d${n}">Two rows answer 47 times 36. The top row writes the answer as its first token, after one pass through the model. The bottom row first writes the partial products 47 times 30 equals 1410 and 47 times 6 equals 282, then their sum, 1692, and then the answer: sixteen tokens, sixteen passes, and the last one can read the partial results.</desc></svg></div>
        <div class="panel">
          <div class="btns"><button class="btn primary" type="button" data-a="replay">Replay</button><button class="btn" type="button" data-a="step">Next token</button></div>
          <div class="say" aria-live="polite"></div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s), svg = $('svg'), say = $('.say');
    const cw = 35, x0 = 104;
    let t = (R + 1) * DT, raf = 0, t0 = 0, seen = null;
    const END = (R + 1) * DT;
    function tok(x, y, w, label, col, strong) {
      return `<g style="${pal(col)}"><rect class="${strong ? 'pd' : 'pf'}" x="${x}" y="${y}" width="${w}" height="22" rx="5"/><text x="${x + w / 2}" y="${y + 15}" text-anchor="middle" style="fill:${strong ? 'var(--surface)' : 'var(--ink)'};font-weight:700;font-size:${label.length > 3 ? 10.5 : 12}px">${esc(label)}</text></g>`;
    }
    function stack(x, y, w, col) {
      let s = '';
      for (let i = 0; i < LAY; i++) s += `<g style="${pal(col)}"><rect class="pf" x="${x + 3}" y="${y + i * 8}" width="${w - 6}" height="6" rx="1.5" style="stroke-width:1"/></g>`;
      return s;
    }
    function paint() {
      const s = Math.min(R, Math.floor(Math.max(0, t) / DT));        // tokens of the bottom row written so far
      const P = [];
      // top row
      P.push(`<g style="${pal('rose')}"><text class="pt" x="8" y="22" style="font-weight:700;font-size:13px">Answer at once</text></g><text class="sm" x="8" y="38">one pass</text>`);
      P.push(`<text class="ink" x="${x0 - 6}" y="82" text-anchor="end" style="font-size:13px">${esc(T.prompt)}</text>`);
      if (s >= 1) { P.push(stack(x0, 30, cw - 2, 'rose')); P.push(tok(x0, 66, cw * 1.4, T.once[0] + '?', 'rose', true)); }
      P.push(`<g style="${pal('rose')}"><text class="pt" x="712" y="78" text-anchor="end" style="font-weight:700;font-size:15px">${s >= 1 ? 1 : 0}</text></g><text class="sm" x="712" y="94" text-anchor="end">passes</text>`);
      // bottom row
      const yb = 176;
      P.push(`<g style="${pal('teal')}"><text class="pt" x="8" y="${yb - 4}" style="font-weight:700;font-size:13px">Think first</text></g><text class="sm" x="8" y="${yb + 12}">a pass per token</text>`);
      P.push(`<text class="ink" x="${x0 - 6}" y="${yb + 38}" text-anchor="end" style="font-size:13px">${esc(T.prompt)}</text>`);
      for (let i = 0; i < s; i++) {
        const x = x0 + i * cw, last = i === R - 1, col = last ? 'teal' : 'gold';
        P.push(stack(x, yb - 14, cw - 2, last ? 'teal' : 'gold'));
        P.push(tok(x, yb + 22, cw - 3, T.steps[i], col, last));
      }
      if (s === R) {
        const xl = x0 + (R - 1) * cw + (cw - 3) / 2;
        T.reads.forEach(j => {
          const xj = x0 + j * cw + (cw - 3) / 2;
          P.push(`<g style="${pal('teal')}"><path class="ps" d="M${xl} ${yb + 46} C ${xl} ${yb + 78}, ${xj} ${yb + 78}, ${xj} ${yb + 46}" style="stroke-width:1.8;stroke-dasharray:4 3"/></g>`);
        });
        P.push(`<g style="${pal('teal')}"><text class="pt" x="${x0 + 7 * cw}" y="${yb + 86}" text-anchor="middle" style="font-weight:700">attention reads the partial results back</text></g>`);
        P.push(`<text class="sm" x="${x0 + (R - 1) * cw + cw / 2}" y="${yb - 20}" text-anchor="middle" style="font-weight:700">answer</text>`);
      }
      P.push(`<g style="${pal('teal')}"><text class="pt" x="712" y="${yb + 34}" text-anchor="end" style="font-weight:700;font-size:15px">${s}</text></g><text class="sm" x="712" y="${yb + 50}" text-anchor="end">passes</text>`);
      P.push(`<line x1="8" x2="712" y1="124" y2="124" style="stroke:var(--line)"/>`);
      svg.innerHTML = `<desc id="c11thk-d${n}">${esc(svg.querySelector('desc') ? svg.querySelector('desc').textContent : '')}</desc>` + P.join('');
      say.innerHTML = s === 0 ? '<b>The same question twice.</b> Each row may only write tokens; each token costs one pass.'
        : s < R ? `<b>Token ${s} of ${R}.</b> The top row had to produce its answer from a single pass. The bottom row is still working: every token it writes is one more pass, and later tokens can read it.`
          : `<b>${R} passes against 1.</b> The last token only has to copy a result already on the page. Writing the steps turns a hard one-pass problem into many easy ones, at ${R} times the cost.`;
      return s;
    }
    function stop() { if (raf) { cancelAnimationFrame(raf); raf = 0; } }
    function frame(now) {
      if (!visible(svg)) { stop(); t = END; paint(); rearm(); return; }
      t = Math.max(0, (now - t0) / 1000); if (t >= END) { stop(); t = END; }
      paint(); if (raf) raf = requestAnimationFrame(frame);
    }
    function rearm() { seen && seen.disconnect(); seen = whenSeen(el, () => { if (!reduced()) play(); }); }
    function play() { stop(); if (reduced()) { t = END; paint(); return; } t = 0; t0 = performance.now(); paint(); raf = requestAnimationFrame(frame); }
    $('[data-a=replay]').addEventListener('click', play);
    $('[data-a=step]').addEventListener('click', () => {
      stop();
      const s = Math.min(R, Math.floor(t / DT));
      t = s >= R ? 0 : (s + 1) * DT + 0.001;
      paint();
    });
    paint();
    seen = whenSeen(el, () => { if (!reduced()) play(); });
    return { redraw() { if (!raf) paint(); }, onSlide() { if (!raf) paint(); }, destroy() { stop(); seen && seen.disconnect(); }, _paint: paint };
  };

  /* ====================================================================
     c11grpo: a toy GRPO run
     ==================================================================== */
  W.c11grpo = function (el) {
    const n = ++uid, GS = [2, 4, 8, 16], STEPS = 200;
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'GRPO')}</b><span class="mini">a toy policy with four ways to answer; each step samples a group, scores it 1 or 0, and moves toward the answers that beat the group</span></div>
      <div class="bench-b c11-k c11-grp">
        <div><svg viewBox="0 0 560 300" role="img" aria-labelledby="c11grp-desc${n}"><desc id="c11grp-desc${n}">Top: this step's group of answers, each marked right or wrong with its advantage. Middle: the policy's probability for each of the four ways to answer. Bottom: accuracy and the average answer length over the training steps.</desc></svg></div>
        <div class="panel">
          ${ctl(n, 'c11grp-g', 'group size G', GS.length - 1, 2)}
          ${ctl(n, 'c11grp-d', 'questions', L.DIFFS.length - 1, 1)}
          <div class="btns"><button class="btn primary" type="button" data-a="play">Train</button><button class="btn" type="button" data-a="step">One step</button><button class="btn" type="button" data-a="reset">Reset</button></div>
          <div class="metrics"><div><span>accuracy</span><b class="m-a">–</b></div><div><span>tokens per answer</span><b class="m-l">–</b></div><div><span>groups with no signal</span><b class="m-f">–</b></div></div>
        </div>
      </div>
      <div class="c11-k" style="margin-top:.5em"><div class="say" aria-live="polite"></div></div>`;
    const $ = s => el.querySelector(s), svg = $('svg'), say = $('.say');
    const S = { g: $(`#c11grp-g${n}`), d: $(`#c11grp-d${n}`) };
    let run = null, t = 0, raf = 0, t0 = 0, tStart = 0;
    function compute() { run = L.trainGRPO({ G: GS[+S.g.value], diff: +S.d.value, steps: STEPS, seed: 7 }); }
    function draw() {
      const G = GS[+S.g.value], D = L.DIFFS[+S.d.value];
      $(`#c11grp-go${n}`).textContent = G; $(`#c11grp-do${n}`).textContent = D.name;
      const st = Math.max(0, Math.min(STEPS, Math.round(t))), h = run.hist[st], o = [];
      // the group
      o.push(`<text class="ink" x="8" y="14" style="font-weight:700">${st === 0 ? 'Before training' : `Step ${st}: a group of ${G} answers`}</text>`);
      if (h.group) {
        o.push(`<text class="sm" x="552" y="14" text-anchor="end">mean ${h.group.mean.toFixed(2)} · std ${h.group.std.toFixed(2)}</text>`);
        const per = Math.min(G, 8), bw = 66;
        h.group.a.forEach((a, i) => {
          const row = Math.floor(i / per), col = i % per, x = 8 + col * (bw + 2), y = 22 + row * 34, s = L.STRATS[a], ok = h.group.r[i] === 1, A = h.group.adv[i];
          o.push(`<g style="${pal(s.col)}"><rect class="pf" x="${x}" y="${y}" width="${bw}" height="30" rx="5" style="stroke-width:1"/><text class="pt" x="${x + 5}" y="${y + 12}" style="font-size:10px">${esc(s.short)}</text></g>`);
          o.push(`<g style="${pal(ok ? 'green' : 'rose')}"><text class="pt" x="${x + 5}" y="${y + 25}" style="font-weight:700">${ok ? '✓' : '✗'}</text></g><text class="ink" x="${x + bw - 5}" y="${y + 25}" text-anchor="end" style="font-size:11px">A ${A > 0 ? '+' : A < 0 ? '−' : ''}${Math.abs(A).toFixed(2)}</text>`);
        });
        if (h.group.std === 0) o.push(`<g style="${pal('rose')}"><text class="pt" x="552" y="${G > 8 ? 98 : 64}" text-anchor="end" style="font-weight:700">all the same: no signal</text></g>`);
      } else o.push(`<text class="sm" x="8" y="42">Press Train or One step: the group of answers for each step appears here.</text>`);
      // the policy
      const yp = 104;
      o.push(`<text class="sm" x="8" y="${yp + 8}">policy</text>`);
      L.STRATS.forEach((s, i) => {
        const x = 64 + i * 122, p = h.pi[i];
        o.push(`<g style="${pal(s.col)}"><rect class="pf" x="${x}" y="${yp}" width="112" height="12" rx="3" style="stroke-width:.8"/><rect class="pd" x="${x}" y="${yp}" width="${(112 * p).toFixed(1)}" height="12" rx="3"/><text class="pt" x="${x}" y="${yp + 25}" style="font-size:10.5px">${esc(s.name)} ${(100 * p).toFixed(0)}%</text></g>`);
      });
      // the curves
      const cx = 44, cw2 = 466, cy = 150, ch = 118, X = i => cx + cw2 * i / STEPS, Ya = v => cy + ch - ch * v, Yl = v => cy + ch - ch * v / 1000;
      o.push(`<rect x="${cx}" y="${cy}" width="${cw2}" height="${ch}" style="fill:none;stroke:var(--line)"/>`);
      [0, 0.5, 1].forEach(v => o.push(`<text class="sm" x="${cx - 4}" y="${Ya(v) + 4}" text-anchor="end">${v}</text>`));
      [0, 500, 1000].forEach(v => o.push(`<text class="sm" x="${cx + cw2 + 4}" y="${Yl(v) + 4}">${v}</text>`));
      [0, 100, 200].forEach(v => o.push(`<text class="sm" x="${X(v)}" y="${cy + ch + 14}" text-anchor="middle">${v}</text>`));
      o.push(`<text class="sm" x="${cx + cw2 / 2}" y="${cy + ch + 28}" text-anchor="middle">training step</text>`);
      const pa = [], pl = [];
      for (let i = 0; i <= st; i++) { pa.push(`${X(i).toFixed(1)},${Ya(run.hist[i].acc).toFixed(1)}`); pl.push(`${X(i).toFixed(1)},${Yl(run.hist[i].len).toFixed(1)}`); }
      o.push(`<g style="${pal('green')}"><polyline class="ps" points="${pa.join(' ')}" style="stroke-width:2.4"/><text class="pt" x="${cx + 6}" y="${cy + 14}" style="font-weight:700">accuracy (left)</text></g>`);
      o.push(`<g style="${pal('orange')}"><polyline class="ps" points="${pl.join(' ')}" style="stroke-width:2.4"/><text class="pt" x="${cx + cw2 - 6}" y="${cy + 14}" text-anchor="end" style="font-weight:700">tokens per answer (right)</text></g>`);
      svg.innerHTML = o.join('');
      $('.m-a').textContent = (100 * h.acc).toFixed(0) + '%'; $('.m-l').textContent = h.len.toFixed(0);
      $('.m-f').textContent = st === 0 ? '–' : `${h.flat} of ${st}`;
      const fr = st ? h.flat / st : 0;
      say.innerHTML = st === 0 ? `<b>The base model</b> answers at once ${(100 * L.P0[0]).toFixed(0)}% of the time. Rewards check only the final answer; nothing rewards length. Watch what happens to the length anyway.`
        : st < STEPS ? `<b>Step ${st}.</b> Answers that beat their group's mean get a positive advantage and become more likely; the rest become less likely.`
          : `<b>After ${STEPS} steps</b> with groups of ${G} on ${D.name} questions: accuracy ${(100 * run.hist[0].acc).toFixed(0)}% → ${(100 * h.acc).toFixed(0)}%, answers ${run.hist[0].len.toFixed(0)} → ${h.len.toFixed(0)} tokens. ${fr > 0.3 ? `${(100 * fr).toFixed(0)}% of the groups were all right or all wrong and taught nothing.` : 'Longer answers won because they were right more often.'}`;
      return h;
    }
    function stop() { if (raf) { cancelAnimationFrame(raf); raf = 0; } }
    function frame(now) {
      if (!visible(svg)) { stop(); t = STEPS; draw(); return; }
      t = Math.min(STEPS, tStart + (now - t0) / 1000 * STEPS / 8);
      draw(); if (t >= STEPS) stop(); else raf = requestAnimationFrame(frame);
    }
    function play() {
      stop(); if (t >= STEPS) t = 0;
      if (reduced()) { t = STEPS; draw(); return; }
      tStart = t; t0 = performance.now(); raf = requestAnimationFrame(frame);
    }
    function reset() { stop(); t = 0; draw(); }
    Object.values(S).forEach(s => s.addEventListener('input', () => { compute(); reset(); }));
    $('[data-a=play]').addEventListener('click', play);
    $('[data-a=step]').addEventListener('click', () => { stop(); t = Math.min(STEPS, Math.floor(t) + 1); draw(); });
    $('[data-a=reset]').addEventListener('click', reset);
    compute(); draw();
    return { redraw() { if (!raf) draw(); }, onSlide() { if (!raf) draw(); }, destroy() { stop(); }, _draw: draw, _set(v) { stop(); t = v; return draw(); } };
  };

  /* ====================================================================
     c11budget: what thinking costs
     ==================================================================== */
  W.c11budget = function (el) {
    const n = ++uid, BITS = [16, 8, 4], TH = [0, 500, 1000, 2000, 4000, 8000, 16000, 32000], NS = [1, 2, 4, 8, 16, 32, 64];
    const L10 = () => W.c11lib10;
    const kfmt = c => (c >= 1000 ? (c / 1000) + 'k' : String(c));
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'What thinking costs')}</b><span class="mini">a ${L.PROMPT}-token question, T thinking tokens and a ${L.ANSWER}-token answer, N answers sampled together; speed limit and memory as in 11.10</span></div>
      <div class="bench-b c11-k c11-bud">
        <div><svg viewBox="0 0 560 250" role="img" aria-labelledby="c11bud-d${n}"><desc id="c11bud-d${n}">Three bars: the time to write the answers at the memory-bandwidth limit, the memory for the weights and the KV caches against the chip's memory, and the number of tokens generated in total.</desc></svg></div>
        <div class="panel">
          <div class="sel"><label for="c11bud-m${n}">model</label><select id="c11bud-m${n}"></select>
          <label for="c11bud-c${n}">chip</label><select id="c11bud-c${n}"></select></div>
          ${ctl(n, 'c11bud-b', 'bits per weight', BITS.length - 1, 2)}
          ${ctl(n, 'c11bud-t', 'thinking tokens T', TH.length - 1, 4)}
          ${ctl(n, 'c11bud-n', 'answers in parallel N', NS.length - 1, 0)}
        </div>
      </div>
      <div class="c11-k" style="margin-top:.5em"><div class="say" aria-live="polite"></div></div>`;
    const $ = s => el.querySelector(s), svg = $('svg'), say = $('.say');
    const S = { m: $(`#c11bud-m${n}`), c: $(`#c11bud-c${n}`), b: $(`#c11bud-b${n}`), t: $(`#c11bud-t${n}`), n: $(`#c11bud-n${n}`) };
    function fill() {
      const lib = L10(); if (!lib) return false;
      if (!S.m.options.length) {
        S.m.innerHTML = lib.MODELS.map((m, i) => `<option value="${i}"${i === 1 ? ' selected' : ''}>${m.name} (${m.full})</option>`).join('');
        S.c.innerHTML = lib.DEVICES.map((d, i) => `<option value="${i}"${i === 1 ? ' selected' : ''}>${d.name}</option>`).join('');
      }
      return true;
    }
    const fs = s => (s >= 3600 ? (s / 3600).toFixed(1) + ' h' : s >= 100 ? (s / 60).toFixed(1) + ' min' : s >= 10 ? s.toFixed(0) + ' s' : s.toFixed(1) + ' s');
    const fG = b => { const g = b / 1e9; return g >= 100 ? g.toFixed(0) : g >= 10 ? g.toFixed(1) : g.toFixed(2); };
    function draw() {
      if (!fill()) { say.textContent = 'This simulation needs the 11.10 library (widgets-ch11j.js).'; return null; }
      const lib = L10(), m = lib.MODELS[+S.m.value], d = lib.DEVICES[+S.c.value], bits = BITS[+S.b.value], T = TH[+S.t.value], N = NS[+S.n.value];
      $(`#c11bud-bo${n}`).textContent = bits; $(`#c11bud-to${n}`).textContent = kfmt(T); $(`#c11bud-no${n}`).textContent = N;
      const r = L.budget(m, d, bits, T, N), base = L.budget(m, d, bits, 0, 1), memC = d.mem * 1e9, fits = r.mem <= memC, o = [];
      const bar = (y, label, val, frac, col, note) => {
        o.push(`<text class="ink" x="8" y="${y}" style="font-weight:700">${label}</text><text class="ink" x="552" y="${y}" text-anchor="end" style="font-weight:700">${val}</text>`);
        o.push(`<g style="${pal(col)}"><rect class="pf" x="8" y="${y + 8}" width="544" height="18" rx="4" style="stroke-width:1"/><rect class="pd" x="8" y="${y + 8}" width="${(544 * Math.max(0.004, Math.min(1, frac))).toFixed(1)}" height="18" rx="4"/></g>`);
        o.push(`<text class="sm" x="8" y="${y + 42}">${note}</text>`);
      };
      const tmax = 600;
      bar(20, 'Time to the answer (at least)', fs(r.time), Math.log10(1 + r.time) / Math.log10(1 + tmax), 'blue', `${r.steps.toLocaleString('en-US')} decoding steps; without thinking: ${fs(base.time)} (bar on a log scale up to 10 min)`);
      bar(100, `Memory on a ${d.mem} GB chip`, `${fG(r.mem)} GB${fits ? '' : ': does not fit'}`, r.mem / Math.max(memC, r.mem), fits ? 'teal' : 'rose', `weights ${fG(r.w)} GB + KV caches ${fG(r.kv)} GB for ${N} answer${N > 1 ? 's' : ''}`);
      bar(180, 'Tokens generated (billed as output by APIs)', (r.tokens).toLocaleString('en-US'), r.tokens / (64 * 32200), 'orange', `${N} × (${T.toLocaleString('en-US')} thinking + ${L.ANSWER} answer)`);
      svg.innerHTML = o.join('');
      say.innerHTML = `<b>${m.full}, ${bits} bits, on the ${d.name.split(',')[0]}:</b> ${T ? `${T.toLocaleString('en-US')} thinking tokens make the answer ${(r.time / base.time).toFixed(0)} times slower than answering at once` : 'no thinking: the fastest answer'}. ${N > 1 ? `Sampling ${N} answers together costs little extra time but ${N} KV caches and ${N} times the tokens.` : 'Longer thinking costs time; more answers in parallel cost memory.'}`;
      return r;
    }
    Object.values(S).forEach(s => s.addEventListener('input', draw));
    draw();
    return { redraw: draw, onSlide: draw, _draw: draw };
  };
})();
