/* Chapter 11 (Transformers and large language models), second widget file: Section 11.2 (self-attention).
   c11seq     a recurrent network reads one token per step; attention links every pair of tokens in one step
   c11scale   why the scores are divided by sqrt(d_k): eight scores, their softmax, with and without the scaling
   c11attn    a hand-built attention head on "The animal didn't cross the street because it was too tired/wide":
              pick a query word, see its scores, scaled scores, weights and output, and the whole weight matrix A
   The numbers match tools/figures/fig112.py (the same features, matrices and seeded draws).
   Needs widgets-ch11a.js first (W.c11lib.softmax and the .c11- styles).
   Contract: Widgets.NAME(el, ctx) -> { redraw(), onSlide?(), destroy?() }. Fixed height in every state. */
(function () {
  'use strict';
  const root = typeof window !== 'undefined' ? window : globalThis;
  const W = (root.Widgets = root.Widgets || {});
  let uid = 0;
  const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const softmax = z => { const m = Math.max(...z), e = z.map(v => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0); return e.map(v => v / s); };

  /* ---------------- the hand-built head (same as fig112.py) ---------------- */
  // features: animate noun, place noun, pronoun, ending (+1 tired, -1 wide; assumed already mixed into "it")
  const WORDS = ['The', 'animal', "didn't", 'cross', 'the', 'street', 'because', 'it', 'was', 'too'];
  const WQ = [[0, 0], [0, 0], [1.5, 1.5], [1.5, -1.5]];
  const WK = [[1.5, 0], [0, 1.5], [0, 0], [0, 0]];
  const WV = [[1, 0], [0, 1], [0, 0], [0, 0]];
  const matmul = (A, B) => A.map(r => B[0].map((_, j) => r.reduce((s, v, k) => s + v * B[k][j], 0)));
  function toyHead(ending) {
    const words = WORDS.concat([ending]), mood = ending === 'tired' ? 1 : -1;
    const X = words.map(() => [0, 0, 0, 0]);
    X[1][0] = 1; X[5][1] = 1; X[7][2] = 1; X[7][3] = mood; X[10][3] = mood;
    const Q = matmul(X, WQ), K = matmul(X, WK), V = matmul(X, WV), dk = 2;
    const S = Q.map(q => K.map(k => q[0] * k[0] + q[1] * k[1]));
    const Z = S.map(r => r.map(v => v / Math.sqrt(dk)));
    const A = Z.map(softmax);
    const H = A.map(a => [0, 1].map(j => a.reduce((s, w, i) => s + w * V[i][j], 0)));
    return { words, X, Q, K, V, S, Z, A, H };
  }
  // why sqrt(d_k): fig112.py, seed 112
  const SCALE = {
    dk: [1, 2, 4, 8, 16, 32, 64, 128, 256, 512],
    z: [2.22, 0.938, 0.215, 0.175, -0.577, -0.945, -0.968, -1.33],
    spread: [1.0, 1.42, 1.99, 2.83, 4.0, 5.66, 7.93, 11.31, 16.1, 22.79],
    avgRaw: [0.312, 0.403, 0.522, 0.644, 0.752, 0.825, 0.875, 0.914, 0.936, 0.961],
    avgScaled: [0.312, 0.325, 0.342, 0.35, 0.354, 0.359, 0.358, 0.358, 0.358, 0.363]
  };
  W.c11lib2 = { toyHead, SCALE, matmul };
  if (typeof document === 'undefined') return;

  const G = () => root.GD;
  const reduced = () => (G() && G().reducedMotion) ? G().reducedMotion() : false;
  function whenSeen(el, cb) {
    if (!('IntersectionObserver' in root)) { cb(); return { disconnect() {} }; }
    const io = new IntersectionObserver(es => { if (es.some(e => e.isIntersecting)) { io.disconnect(); cb(); } }, { threshold: 0.35 });
    io.observe(el);
    return io;
  }
  const f2 = v => (Math.abs(v) < 0.005 ? 0 : v).toFixed(2);

  if (!document.getElementById('c11b-style')) {
    const st = document.createElement('style'); st.id = 'c11b-style';
    st.textContent = `
.c11-at > svg { max-height: 19em; }
.c11-seqw svg { max-height: 15.5em; }
.c11-hm rect.cell { cursor: pointer; }
.c11-hm text.q { cursor: pointer; }
.c11-hm .sel { fill: none; stroke: var(--ink); stroke-width: 2; }
.c11-seg { display: flex; gap: .3em; flex-wrap: wrap; }
.c11-seg .btn[aria-pressed=true] { background: var(--ink-blue); color: #fff; border-color: var(--ink-blue); }
.c11-at select { font: 600 .9em var(--mono); padding: .15em .25em; border-radius: 6px; border: 1px solid var(--line); background: var(--surface); color: var(--ink); }
.c11-at .lab { font: 600 .8em var(--ui); color: var(--ink-2); display: flex; gap: .5em; align-items: center; flex-wrap: wrap; }
.c11-at .say { font: 400 .82em/1.45 var(--ui); background: var(--sunk); border-radius: 8px; padding: .45em .7em; height: 4.4em; overflow: hidden; }
.c11-sc .say { font: 400 .82em/1.45 var(--ui); background: var(--sunk); border-radius: 8px; padding: .45em .7em; height: 4.4em; overflow: hidden; }
`;
    document.head.appendChild(st);
  }

  /* ====================================================================
     c11seq: one token at a time versus all pairs at once
     ==================================================================== */
  W.c11seq = function (el) {
    const toks = WORDS.concat(['tired']), n = toks.length, IT = 7, AN = 1;
    const head = toyHead('tired'), arow = head.A[IT];
    const widths = toks.map(t => Math.max(34, 7.6 * t.length + 16)), gap = 6;
    const tot = widths.reduce((a, b) => a + b, 0) + gap * (n - 1), x0 = (720 - tot) / 2;
    const xs = []; let x = x0; widths.forEach(w => { xs.push(x + w / 2); x += w + gap; });
    const KEEP = 0.7;   // illustration: share of the "animal" signal kept at each update of h
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'One step at a time, or all at once')}</b><span class="mini">memory fading in the top row: illustration</span></div>
      <div class="c11-wrap c11-seqw">
        <svg viewBox="0 0 720 262" role="img" aria-label="Top: a recurrent network reads the sentence one token per step and carries one memory vector h from step to step; the trace of the word animal fades as it is passed along. Bottom: attention connects the word it to every other word in a single step, with the thickest line to animal."></svg>
        <div class="c11-msg"></div>
        <div class="btns"><button class="btn" data-a="reset">Reset</button><button class="btn" data-a="step">Next step</button><button class="btn primary" data-a="play">Play</button></div>
      </div>`;
    const $ = s => el.querySelector(s), svg = $('svg');
    const msgs = ['Both read the same sentence. Watch how many steps each needs before <b>it</b> can use <b>animal</b>.'];
    for (let t = 1; t <= n; t++) {
      if (t === 1) msgs.push('Step 1. The recurrent network has read only <b>The</b>. Attention has already compared every pair of tokens, all in parallel.');
      else if (t === 2) msgs.push('Step 2. The recurrent network reads <b>animal</b> and stores it in its memory vector <b>h</b>.');
      else if (t === IT + 1) msgs.push(`Step ${t}. The recurrent network reaches <b>it</b>. What is left of <b>animal</b> had to survive ${IT - AN} updates of <b>h</b>.`);
      else if (t === n) msgs.push(`Done: ${n} steps one after another for the recurrent network, one parallel step for attention, where <b>it</b> reads <b>animal</b> directly.`);
      else msgs.push(`Step ${t}. The recurrent network reads <b>${esc(toks[t - 1])}</b>; everything it knows so far is squeezed into <b>h</b>.`);
    }
    $('.c11-msg').innerHTML = msgs.map(m => `<div>${m}</div>`).join('');
    let cur = 0, timer = 0, seen = null;
    function draw() {
      const t = cur, p = [];
      // titles and step counters
      p.push(`<text class="c11-svgt" x="12" y="20">Recurrent network: one token per step, one memory vector h</text>`);
      p.push(`<text class="c11-svgt s" x="708" y="20" text-anchor="end">steps so far: ${Math.min(t, n)}</text>`);
      p.push(`<text class="c11-svgt" x="12" y="150">Attention: every token looks at every other token in one step</text>`);
      p.push(`<text class="c11-svgt s" x="708" y="150" text-anchor="end">steps so far: ${t >= 1 ? 1 : 0}</text>`);
      // RNN lane
      toks.forEach((w, i) => {
        const read = i < t, now = i === t - 1, cls = i === AN ? 'p-blue' : (i === IT ? 'p-purple' : 'p-slate');
        p.push(`<g class="${cls}" opacity="${read ? 1 : 0.35}"><rect x="${(xs[i] - widths[i] / 2).toFixed(1)}" y="32" width="${widths[i].toFixed(1)}" height="26" rx="6" style="fill:var(--ps);stroke:var(--pc);stroke-width:${now ? 2.6 : 1.3}"/>
          <text class="c11-svgt" x="${xs[i].toFixed(1)}" y="50" text-anchor="middle">${esc(w)}</text></g>`);
        if (read) {
          const left = i >= AN ? Math.pow(KEEP, i - AN) : 0;
          p.push(`<line x1="${xs[i].toFixed(1)}" y1="58" x2="${xs[i].toFixed(1)}" y2="74" style="stroke:var(--ink-2);stroke-width:1.3"/>`);
          p.push(`<g class="p-slate"><rect x="${(xs[i] - 15).toFixed(1)}" y="76" width="30" height="24" rx="5" style="fill:var(--surface);stroke:var(--pc);stroke-width:1.3"/></g>`);
          if (left > 0) p.push(`<g class="p-blue"><rect x="${(xs[i] - 15).toFixed(1)}" y="76" width="30" height="24" rx="5" style="fill:var(--pc);stroke:none" opacity="${(0.85 * left).toFixed(2)}"/></g>`);
          p.push(`<text class="c11-svgt s" x="${xs[i].toFixed(1)}" y="92" text-anchor="middle" style="font-weight:700">h</text>`);
          if (i > 0) p.push(`<path d="M${(xs[i - 1] + 15).toFixed(1)},88 L${(xs[i] - 19).toFixed(1)},88" style="stroke:var(--ink-2);stroke-width:1.5"/><path d="M${(xs[i] - 15).toFixed(1)},88 l-6,-4 v8 z" style="fill:var(--ink-2)"/>`);
        }
      });
      if (t > IT) p.push(`<text class="c11-svgt s" x="${xs[IT].toFixed(1)}" y="118" text-anchor="middle">${Math.round(100 * Math.pow(KEEP, IT - AN))} % of animal left</text>`);
      // attention lane
      const y = 178;
      if (t >= 1) toks.forEach((w, j) => {
        if (j === IT) return;
        const x1 = xs[IT], x2 = xs[j], h = 16 + 0.1 * Math.abs(x2 - x1), wgt = arow[j];
        p.push(`<g class="p-purple"><path d="M${x1.toFixed(1)},${y + 13} C${x1.toFixed(1)},${(y + 13 + h).toFixed(1)} ${x2.toFixed(1)},${(y + 13 + h).toFixed(1)} ${x2.toFixed(1)},${y + 13}" style="fill:none;stroke:var(--pc);stroke-width:${(1 + 8 * wgt).toFixed(1)};opacity:${(0.25 + 0.75 * Math.min(1, wgt / 0.7)).toFixed(2)}"/></g>`);
      });
      toks.forEach((w, i) => {
        const cls = i === AN ? 'p-blue' : (i === IT ? 'p-purple' : 'p-slate');
        p.push(`<g class="${cls}" opacity="${t >= 1 ? 1 : 0.35}"><rect x="${(xs[i] - widths[i] / 2).toFixed(1)}" y="${y - 13}" width="${widths[i].toFixed(1)}" height="26" rx="6" style="fill:var(--ps);stroke:var(--pc);stroke-width:${t >= 1 ? 2 : 1.3}"/>
          <text class="c11-svgt" x="${xs[i].toFixed(1)}" y="${y + 5}" text-anchor="middle">${esc(w)}</text></g>`);
      });
      if (t >= 1) p.push(`<text class="c11-svgt s" x="${xs[AN].toFixed(1)}" y="${y + 36}" text-anchor="middle">${f2(arow[AN])}</text>`);
      svg.innerHTML = p.join('');
      [...el.querySelectorAll('.c11-msg > div')].forEach((d, k) => d.classList.toggle('on', k === t));
      $('[data-a=step]').disabled = t >= n;
    }
    function show(i) { cur = Math.max(0, Math.min(n, i)); draw(); }
    function stop() { clearInterval(timer); timer = 0; $('[data-a=play]').textContent = 'Play'; }
    function play() {
      if (timer) { stop(); return; }
      if (reduced()) { show(n); return; }
      if (cur >= n) show(0);
      $('[data-a=play]').textContent = 'Pause';
      timer = setInterval(() => { if (!el.offsetParent) { stop(); return; } if (cur >= n) stop(); else show(cur + 1); }, 1100);
    }
    $('[data-a=reset]').onclick = () => { stop(); show(0); };
    $('[data-a=step]').onclick = () => { stop(); show(cur + 1); };
    $('[data-a=play]').onclick = play;
    show(n);
    seen = whenSeen(el, () => { if (!reduced()) { show(0); play(); } });
    return {
      redraw() {},
      onSlide() { if (!timer && !reduced() && cur < n && cur > 0) play(); },
      destroy() { stop(); if (seen) seen.disconnect(); }
    };
  };

  /* ====================================================================
     c11scale: why divide by sqrt(d_k)
     ==================================================================== */
  W.c11scale = function (el) {
    const id = 'c11s-' + (++uid);
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Why divide by √d_k')}</b></div>
      <div class="bench-b c11-sc">
        <div><svg viewBox="0 0 380 250" role="img" aria-label="Bar chart of the softmax weights of eight keys. Without the scaling, a larger key dimension stretches the scores and almost all the weight goes to one key; with the scaling the weights stay spread out."></svg></div>
        <div class="panel">
          <div class="ctl"><div class="r"><label for="${id}-d">Key dimension d<sub>k</sub></label><output for="${id}-d"></output></div><input type="range" id="${id}-d" min="0" max="9" step="1" value="6"></div>
          <label class="chk"><input type="checkbox" id="${id}-s"> Divide the scores by √d<sub>k</sub></label>
          <div class="metrics"><div><span>Spread of q·k</span><b class="m0"></b></div><div><span>Largest weight here</span><b class="m1"></b></div><div><span>Average largest (2,000 sets)</span><b class="m2"></b></div></div>
          <div class="say" aria-live="polite"></div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s), dIn = $(`#${id}-d`), dOut = $(`output[for="${id}-d"]`), sIn = $(`#${id}-s`), svg = $('svg');
    function draw() {
      const i = +dIn.value, dk = SCALE.dk[i], on = sIn.checked, rt = Math.sqrt(dk);
      const s = SCALE.z.map(z => z * rt), used = on ? SCALE.z : s, p = softmax(used);
      dOut.textContent = String(dk);
      const rows = [`<text class="c11-svgt s" x="8" y="16">key</text><text class="c11-svgt s" x="118" y="16" text-anchor="end">score used</text><text class="c11-svgt s" x="130" y="16">softmax weight</text>`];
      p.forEach((w, k) => {
        const y = 26 + k * 27, bw = Math.max(1.5, w * 236);
        rows.push(`<text class="c11-svgt" x="8" y="${y + 15}">k${k + 1}</text><text class="c11-svgt m" x="118" y="${y + 15}" text-anchor="end">${used[k].toFixed(1)}</text>
          <g class="${k === 0 ? 'p-gold' : 'p-blue'}"><rect x="130" y="${y + 2}" width="${bw.toFixed(1)}" height="19" rx="4" style="fill:var(--ps);stroke:var(--pc);stroke-width:1.4"/></g>
          <text class="c11-svgt s" x="${(136 + bw).toFixed(1)}" y="${y + 16}">${w.toFixed(2)}</text>`);
      });
      svg.innerHTML = rows.join('');
      $('.m0').textContent = `${SCALE.spread[i].toFixed(1)} (√d_k ${rt.toFixed(1)})`;
      $('.m1').textContent = Math.max(...p).toFixed(2);
      $('.m2').textContent = (on ? SCALE.avgScaled[i] : SCALE.avgRaw[i]).toFixed(2);
      $('.say').innerHTML = on
        ? `Scaled: the scores keep the same size for every d<sub>k</sub>, so the weights stay spread out (largest ${Math.max(...p).toFixed(2)}) and every key still gets some gradient.`
        : (dk <= 2 ? `With d<sub>k</sub> = ${dk} the raw scores are small and the weights are spread out. Now raise d<sub>k</sub>.`
          : `Raw scores grow like √d<sub>k</sub> (here about ${rt.toFixed(1)} times larger), so the softmax puts ${(Math.max(...p) * 100).toFixed(0)} % on one key. A near one-hot softmax has almost no gradient.`);
    }
    dIn.addEventListener('input', draw); sIn.addEventListener('change', draw);
    draw();
    return { redraw: draw };
  };

  /* ====================================================================
     c11attn: a hand-built attention head, row by row
     ==================================================================== */
  W.c11attn = function (el) {
    const id = 'c11t-' + (++uid);
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Self-attention, row by row')}</b><span class="mini">a hand-built head, d<sub>k</sub> = 2</span></div>
      <div class="c11-wrap c11-at">
        <div class="lab">Ending: <span class="c11-seg"><button class="btn" type="button" data-e="tired" aria-pressed="true">…too tired</button><button class="btn" type="button" data-e="wide" aria-pressed="false">…too wide</button></span>
          <span style="margin-left:1em"><label for="${id}-q">Query word</label></span><select id="${id}-q"></select><span>(or click a row of the grid)</span></div>
        <svg viewBox="0 0 720 292" role="img" aria-label="Left: heat map of the attention weights A, one row per query word and one column per key word; darker cells are larger weights; click a row to inspect it. Right: for the chosen query word, each key word's score q·k, the score divided by the square root of 2, and the softmax weight as a bar; below, the output vector.">
          <g class="c11-hm"></g><g class="tab" transform="translate(330,0)"></g></svg>
        <div class="say" aria-live="polite"></div>
      </div>`;
    const $ = s => el.querySelector(s), hm = $('.c11-hm'), tab = $('.tab'), sel = $(`#${id}-q`);
    let ending = 'tired', qi = 7, M = toyHead(ending);
    sel.innerHTML = M.words.map((w, i) => `<option value="${i}">${i + 1}. ${esc(w)}</option>`).join('');
    function draw() {
      M = toyHead(ending);
      const n = M.words.length, cs = 20, L = 70, T = 70;
      sel.options[10].textContent = `11. ${ending}`;
      sel.value = String(qi);
      const p = [];
      M.words.forEach((w, j) => p.push(`<text class="c11-svgt s" transform="translate(${(L + j * cs + cs / 2 + 4).toFixed(1)},${T - 6}) rotate(-60)">${esc(w)}</text>`));
      M.words.forEach((w, i) => {
        p.push(`<text class="c11-svgt s q" data-i="${i}" x="${L - 6}" y="${(T + i * cs + cs / 2 + 4).toFixed(1)}" text-anchor="end" style="${i === qi ? 'font-weight:700;fill:var(--ink)' : ''}">${esc(w)}</text>`);
        M.A[i].forEach((a, j) => p.push(`<g class="p-blue"><rect class="cell" data-i="${i}" x="${(L + j * cs).toFixed(1)}" y="${(T + i * cs).toFixed(1)}" width="${(cs - 1).toFixed(1)}" height="${(cs - 1).toFixed(1)}" style="fill:var(--pc);fill-opacity:${(0.06 + 0.94 * Math.min(1, a / 0.75)).toFixed(3)}"/></g>`));
      });
      p.push(`<rect class="sel" x="${L - 1.5}" y="${(T + qi * cs - 1.5).toFixed(1)}" width="${(n * cs + 2).toFixed(1)}" height="${(cs + 2).toFixed(1)}" rx="3"/>`);
      p.push(`<text class="c11-svgt s" x="4" y="14">rows: queries</text><text class="c11-svgt s" x="4" y="28">columns: keys</text>`);
      hm.innerHTML = p.join('');
      // the table for row qi
      const t = [`<text class="c11-svgt s" x="6" y="14">key</text><text class="c11-svgt s" x="118" y="14" text-anchor="end">q·k</text><text class="c11-svgt s" x="168" y="14" text-anchor="end">÷√2</text><text class="c11-svgt s" x="180" y="14">weight α</text>`];
      const row = M.A[qi], best = row.indexOf(Math.max(...row));
      M.words.forEach((w, j) => {
        const y = 22 + j * 19, bw = Math.max(1, row[j] * 150);
        t.push(`<text class="c11-svgt" x="6" y="${(y + 13).toFixed(1)}" style="${j === best && row[best] > 0.1 ? 'font-weight:700' : 'font-weight:500'}">${esc(w)}</text>
          <text class="c11-svgt m" x="118" y="${(y + 13).toFixed(1)}" text-anchor="end">${f2(M.S[qi][j])}</text>
          <text class="c11-svgt m" x="168" y="${(y + 13).toFixed(1)}" text-anchor="end">${f2(M.Z[qi][j])}</text>
          <g class="p-blue"><rect x="180" y="${(y + 2).toFixed(1)}" width="${bw.toFixed(1)}" height="14" rx="3" style="fill:var(--ps);stroke:var(--pc);stroke-width:1.2"/></g>
          <text class="c11-svgt s" x="${(186 + bw).toFixed(1)}" y="${(y + 13).toFixed(1)}">${row[j].toFixed(2)}</text>`);
      });
      const h = M.H[qi], y0 = 244;
      t.push(`<text class="c11-svgt" x="6" y="${y0 + 14}">output h = Σ α·v</text>`);
      [['animate', 'p-teal'], ['place', 'p-orange']].forEach(([nm, c], k) => {
        const x = 150 + k * 112, bw = Math.max(1, h[k] * 60);
        t.push(`<text class="c11-svgt s" x="${x}" y="${y0 + 6}">${nm}</text><g class="${c}"><rect x="${x}" y="${y0 + 12}" width="${bw.toFixed(1)}" height="13" rx="3" style="fill:var(--ps);stroke:var(--pc);stroke-width:1.2"/></g>
          <text class="c11-svgt m" x="${(x + bw + 5).toFixed(1)}" y="${y0 + 23}">${h[k].toFixed(2)}</text>`);
      });
      tab.innerHTML = t.join('');
      const w = M.words[qi], q = M.Q[qi], uniform = q[0] === 0 && q[1] === 0;
      $('.say').innerHTML = uniform
        ? `<b>${esc(w)}</b> has query q = (0, 0) in this head, so every score is 0 and the weights are equal: 1/11 = ${(1 / 11).toFixed(2)} each. This head has nothing to ask for this word.`
        : `<b>${esc(w)}</b> has query q = (${f2(q[0])}, ${f2(q[1])}). It matches the key of <b>${esc(M.words[best])}</b> best, which gets ${row[best].toFixed(2)} of the weight, so the output carries mostly "${h[0] >= h[1] ? 'animate' : 'place'}".`;
      el.querySelectorAll('[data-e]').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.e === ending)));
    }
    hm.addEventListener('click', e => { const i = e.target.getAttribute && e.target.getAttribute('data-i'); if (i !== null && i !== undefined) { qi = +i; draw(); } });
    sel.addEventListener('change', () => { qi = +sel.value; draw(); });
    el.querySelectorAll('[data-e]').forEach(b => b.addEventListener('click', () => { ending = b.dataset.e; draw(); }));
    draw();
    return { redraw: draw };
  };
})();
