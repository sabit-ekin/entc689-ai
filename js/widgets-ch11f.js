/* Chapter 11 (Transformers and large language models), sixth widget file: Section 11.6 (encoders and decoders).
   c11mask  one attention head with random weights on "the cat sat on the mat" (d = 8, positions added), as an
            encoder (no mask) or a decoder (causal mask). "Change the last word" swaps mat and rug and shows how
            far each row of the output moved: all six rows in the encoder, only the last in the decoder.
   c11gen   a hand-built toy encoder-decoder translating "the black cat" into "le chat noir </s>", step by step:
            the encoder runs once, the decoder once per output token. Cross-attention weights are the softmax
            of hand-set scores, the same scores as CROSS in tools/figures/fig116.py (W.c11lib6.CROSS).
   Needs widgets-ch11a.js (.c11-wrap) and widgets-ch11b.js (.c11-seg) first.
   Contract: Widgets.NAME(el, ctx) -> { redraw(), onSlide?(), destroy?() }. Fixed height in every state. */
(function () {
  'use strict';
  const root = typeof window !== 'undefined' ? window : globalThis;
  const W = (root.Widgets = root.Widgets || {});
  let uid = 0;
  const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  /* ---------------- shared math ---------------- */
  function rng(seed) {
    let a = seed >>> 0, spare = null;
    const u = () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    const n = () => {
      if (spare !== null) { const s = spare; spare = null; return s; }
      let x, y, r2; do { x = 2 * u() - 1; y = 2 * u() - 1; r2 = x * x + y * y; } while (r2 >= 1 || r2 === 0);
      const m = Math.sqrt(-2 * Math.log(r2) / r2); spare = y * m; return x * m;
    };
    return { u, n };
  }
  const mat = (r, c, f) => Array.from({ length: r }, (_, i) => Array.from({ length: c }, (_, j) => f(i, j)));
  const mm = (A, B) => A.map(row => B[0].map((_, j) => row.reduce((s, v, k) => s + v * B[k][j], 0)));
  const T_ = A => A[0].map((_, j) => A.map(r => r[j]));
  function softmaxRow(v) { const m = Math.max.apply(null, v), e = v.map(x => Math.exp(x - m)), s = e.reduce((a, b) => a + b, 0); return e.map(x => x / s); }
  function attention(X, Wq, Wk, Wv, causal) {
    const Q = mm(X, Wq), K = mm(X, Wk), V = mm(X, Wv), dk = Wk[0].length;
    const S = mm(Q, T_(K)).map((r, i) => r.map((v, j) => (causal && j > i ? -Infinity : 1.6 * v / Math.sqrt(dk))));
    const P = S.map(softmaxRow);
    return { P, O: mm(P, V) };
  }
  // the toy scores of fig116.py: rows = the token being written (le, chat, noir, </s>), columns = the, black, cat
  const CROSS = [[2.2, 0.0, 0.9], [0.0, 0.4, 2.5], [-0.5, 2.6, 0.2], [0.5, 0.4, 0.9]];
  const crossWeights = () => CROSS.map(softmaxRow);

  // the mask demo: embeddings per word (seeded by the word) plus a small position vector
  function maskModel() {
    const d = 8, R = rng(1106);
    const VOC = ['the', 'cat', 'sat', 'on', 'mat', 'rug'], E = {};
    VOC.forEach(w => { E[w] = Array.from({ length: d }, () => R.n()); });
    const pos = t => Array.from({ length: d }, (_, k) => 0.8 * (k % 2 === 0 ? Math.sin(t / Math.pow(10, k / d)) : Math.cos(t / Math.pow(10, (k - 1) / d))));
    const Wq = mat(d, d, () => R.n() / Math.sqrt(d)), Wk = mat(d, d, () => R.n() / Math.sqrt(d)), Wv = mat(d, d, () => R.n() / Math.sqrt(d));
    const embed = words => words.map((w, t) => E[w].map((v, k) => v + pos(t)[k]));
    const run = (words, causal) => attention(embed(words), Wq, Wk, Wv, causal);
    return { run };
  }
  W.c11lib6 = { rng, attention, softmaxRow, CROSS, crossWeights, maskModel };
  if (typeof document === 'undefined') return;

  const G = () => root.GD;
  const reduced = () => (G() && G().reducedMotion) ? G().reducedMotion() : false;
  function whenSeen(el, cb) {
    if (!('IntersectionObserver' in root)) { cb(); return { disconnect() {} }; }
    const io = new IntersectionObserver(es => { if (es.some(e => e.isIntersecting)) { io.disconnect(); cb(); } }, { threshold: 0.35 });
    io.observe(el);
    return io;
  }

  if (!document.getElementById('c11f-style')) {
    const st = document.createElement('style'); st.id = 'c11f-style';
    st.textContent = `
.c11-mk .row, .c11-gn .row { display: flex; flex-wrap: wrap; gap: .4em .8em; align-items: center; justify-content: space-between; }
.c11-mk .say, .c11-gn .say { font: 400 .82em/1.45 var(--ui); background: var(--sunk); border-radius: 8px; padding: .45em .7em; overflow: hidden; height: 4.5em; }
.c11-mk .say b, .c11-gn .say b { color: var(--ink); }
.c11-mk.bench-b { grid-template-columns: minmax(0, 2.4fr) minmax(0, 1fr); align-items: start; }
.c11-mk svg { width: 100%; height: auto; display: block; max-height: 21em; }
.c11-mk .panel { display: grid; gap: .7em; }
.c11-mk .say { height: 10.5em; }
.c11-gn svg { max-height: 17em; }
.c11-mk .pf, .c11-gn .pf { fill: var(--ps); stroke: var(--pc); stroke-width: 1.4; }
.c11-mk .ps, .c11-gn .ps { stroke: var(--pc); fill: none; }
.c11-mk .pd, .c11-gn .pd { fill: var(--pc); }
.c11-mk .pt, .c11-gn .pt { fill: var(--pc); }
.c11-mk text, .c11-gn text { font: 600 13px var(--ui); fill: var(--ink-2); }
.c11-mk text.ink, .c11-gn text.ink { fill: var(--ink); }
.c11-mk text.sm, .c11-gn text.sm { font-size: 11px; font-weight: 500; }
.c11-gn .off { opacity: .3; }
.c11-gn .on rect { stroke-width: 3; }
@media (max-width: 640px) { .c11-gn .say { height: 7.4em; } .c11-mk .say { height: 7.4em; } }
@container (max-width: 860px) { .c11-mk.bench-b { grid-template-columns: minmax(0, 1fr); } .c11-mk .say { height: 7.4em; } }
.c11-mk .btn { white-space: normal; text-align: left; }
`;
    document.head.appendChild(st);
  }

  /* ====================================================================
     c11mask: encoder or decoder attention; change the last word
     ==================================================================== */
  W.c11mask = function (el) {
    const M = maskModel();
    const BASE = ['the', 'cat', 'sat', 'on', 'the', 'mat'];
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Encoder or decoder attention')}</b><span class="mini">one head, random weights, d = 8</span></div>
      <div class="bench-b c11-mk">
        <div><svg viewBox="40 0 670 314" role="img" aria-label="A six by six grid of attention weights, rows are queries and columns are keys, for the cat sat on the mat. In decoder mode the cells above the diagonal are masked. On the right, a bar per row shows how far that row of the output moved when the last word was changed."></svg></div>
        <div class="panel">
          <div class="c11-seg" role="group" aria-label="Which kind of attention"><button class="btn" type="button" data-m="enc" aria-pressed="true">Encoder (no mask)</button><button class="btn" type="button" data-m="dec" aria-pressed="false">Decoder (causal mask)</button></div>
          <div class="btns"><button class="btn primary" type="button" data-a="swap">Change the last word</button></div>
          <div class="say" aria-live="polite"></div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s), svg = $('svg'), say = $('.say'), swapB = $('[data-a=swap]');
    let causal = false, last = 'mat', changed = false;
    function draw() {
      const words = BASE.slice(0, 5).concat([last]);
      const other = BASE.slice(0, 5).concat([last === 'mat' ? 'rug' : 'mat']);
      const A = M.run(words, causal), B = changed ? M.run(other, causal) : null;
      // "moved" compares the current sentence with the one before the last change
      const moved = B ? A.O.map((r, i) => Math.sqrt(r.reduce((s, v, k) => s + (v - B.O[i][k]) ** 2, 0))) : null;
      const p = [], cs = 36, gx = 120, gy = 48, cl = causal ? 'p-blue' : 'p-teal';
      p.push(`<text class="ink" x="${gx}" y="20" style="font:700 14px var(--ui)">${causal ? 'Decoder: weights with the causal mask' : 'Encoder: weights without a mask'}</text>`);
      words.forEach((w, j) => {
        const hi = j === 5 && changed;
        p.push(`<text class="${hi ? 'ink' : ''}" x="${gx + j * cs + cs / 2}" y="${gy - 8}" text-anchor="middle"${hi ? ' style="font-weight:800"' : ''}>${w}</text>`);
        p.push(`<text class="${hi ? 'ink' : ''}" x="${gx - 8}" y="${gy + j * cs + 23}" text-anchor="end"${hi ? ' style="font-weight:800"' : ''}>${w}</text>`);
      });
      A.P.forEach((row, i) => row.forEach((v, j) => {
        const x = gx + j * cs, y = gy + i * cs;
        if (causal && j > i) {
          p.push(`<rect x="${x + 1}" y="${y + 1}" width="${cs - 2}" height="${cs - 2}" rx="3" style="fill:none;stroke:var(--line)"/>`);
          p.push(`<text class="sm" x="${x + cs / 2}" y="${y + 22}" text-anchor="middle">−∞</text>`);
        } else {
          p.push(`<g class="${cl}"><rect class="pd" x="${x + 1}" y="${y + 1}" width="${cs - 2}" height="${cs - 2}" rx="3" style="opacity:${(0.08 + 0.9 * v).toFixed(2)}"/></g>`);
          p.push(`<text x="${x + cs / 2}" y="${y + 22}" text-anchor="middle" style="font:600 11px var(--mono);fill:${v > 0.5 ? 'var(--surface)' : 'var(--ink)'}">${v.toFixed(2).replace(/^0/, '')}</text>`);
        }
      }));
      const kept = causal ? 21 : 36, rows = moved ? moved.filter(m => m > 1e-9).length : null;
      p.push(`<text class="ink" x="${gx}" y="${gy + 6 * cs + 22}" style="font-weight:700">${kept} of 36 scores kept · token 1 sees ${causal ? 'itself only' : 'all 6 tokens'}</text>`);
      p.push(`<text class="sm" x="${gx}" y="${gy + 6 * cs + 40}">rows: queries · columns: keys · each row sums to 1</text>`);
      // movement bars
      const bx = 430, bw = 230;
      p.push(`<text class="ink" x="${bx}" y="20" style="font:700 14px var(--ui)">How far each output row moved</text>`);
      const mx = 2.2;
      words.forEach((w, i) => {
        const y = gy + i * cs;
        p.push(`<text x="${bx - 8}" y="${y + 23}" text-anchor="end">${w}</text>`);
        p.push(`<rect x="${bx}" y="${y + 8}" width="${bw}" height="${cs - 16}" rx="3" style="fill:var(--sunk)"/>`);
        if (moved) {
          const m = moved[i], zero = m < 1e-9;
          p.push(`<g class="p-orange"><rect class="pd" x="${bx}" y="${y + 8}" width="${Math.min(bw, bw * m / mx).toFixed(1)}" height="${cs - 16}" rx="3"/></g>`);
          p.push(`<text class="ink" x="${bx + bw + 8}" y="${y + 23}" style="font:600 12px var(--mono)">${zero ? '0' : m.toFixed(2)}</text>`);
        }
      });
      p.push(`<text class="ink" x="${bx}" y="${gy + 6 * cs + 22}" style="font-weight:700">${moved ? `rows that moved: ${rows} of 6` : 'rows that moved: –'}</text>`);
      p.push(`<text class="sm" x="${bx}" y="${gy + 6 * cs + 40}">${moved ? 'distance between each output row before and after' : 'press "Change the last word"'}</text>`);
      svg.innerHTML = p.join('');
      swapB.textContent = `Change the last word: ${last} → ${last === 'mat' ? 'rug' : 'mat'}`;
      say.innerHTML = !moved
        ? (causal ? '<b>Decoder.</b> Everything above the diagonal is masked (−∞ before the softmax), so token t sees only tokens 1 to t. Now change the last word.'
                  : '<b>Encoder.</b> Every token attends to all six tokens, before and after it. Change the last word and watch the bars.')
        : (causal ? `<b>Only the last row moved.</b> Rows 1 to 5 never look at token 6, so their weights and outputs are exactly the same as before: the key-value cache can keep them.`
                  : `<b>All six rows moved,</b> because every row attends to the last word. An encoder must recompute everything when any token changes.`);
    }
    el.querySelectorAll('[data-m]').forEach(b => b.addEventListener('click', () => {
      causal = b.dataset.m === 'dec'; changed = false;
      el.querySelectorAll('[data-m]').forEach(x => x.setAttribute('aria-pressed', String(x === b)));
      draw();
    }));
    swapB.addEventListener('click', () => { last = last === 'mat' ? 'rug' : 'mat'; changed = true; draw(); });
    draw();
    return { redraw: draw, onSlide() { draw(); } };
  };

  /* ====================================================================
     c11gen: a toy encoder-decoder translates "the black cat"
     ==================================================================== */
  W.c11gen = function (el) {
    const SRC = ['the', 'black', 'cat'], OUT = ['le', 'chat', 'noir', '</s>'], DIN = ['<s>', 'le', 'chat', 'noir'];
    const Wc = crossWeights();
    const STEPS = 6;   // 0: source only, 1: encoder ran, 2..5: write OUT[k - 2]
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Translate a phrase')}</b><span class="mini">a hand-built toy, not a trained model</span></div>
      <div class="c11-wrap c11-gn">
        <svg viewBox="0 0 720 270" role="img" aria-label="Left: the encoder reads the black cat once and produces three vectors Z. Right: the decoder reads the output so far, starting from the start token, and writes one token per step: le, chat, noir, end. Lines from the decoder to the three encoder vectors show the cross-attention weights of the current step."></svg>
        <div class="row">
          <span class="mini c11-gn-st"></span>
          <div class="btns"><button class="btn" type="button" data-a="prev">Previous</button><button class="btn" type="button" data-a="next">Next</button><button class="btn primary" type="button" data-a="play">Play</button></div>
        </div>
        <div class="say" aria-live="polite"></div>
      </div>`;
    const $ = s => el.querySelector(s), svg = $('svg'), say = $('.say'), playB = $('[data-a=play]');
    let k = 0, timer = 0, seen = null;
    const SAY = [
      '<b>The source.</b> Three English tokens. Nothing has run yet.',
      '<b>The encoder runs once.</b> Every source token attends to all the others (no mask) and gets a final vector: Z. It will not run again.',
      '<b>Step 1.</b> The decoder starts from &lt;s&gt;. Cross-attention looks mostly at "the" (weight W0), and the decoder writes <b>le</b>.',
      '<b>Step 2.</b> "le" is appended to the decoder input. The causal self-attention sees &lt;s&gt; and le; cross-attention looks at "cat" (W1): <b>chat</b>.',
      '<b>Step 3.</b> Now cross-attention jumps back to "black" (W2): French puts the adjective after the noun. The decoder writes <b>noir</b>.',
      '<b>Step 4.</b> The whole source is translated; cross-attention is spread out and the decoder writes the end token <b>&lt;/s&gt;</b>. Generation stops.'
    ].map((s, i) => i >= 2 ? s.replace(/W(\d)/, (_, r) => Wc[+r][[0, 2, 1, 2][+r]].toFixed(2)) : s);
    function draw() {
      const p = [], ex = [60, 140, 220], zy = 84;
      const encOn = k >= 1, step = k - 2;            // step: index of the token being written, or < 0
      // encoder
      p.push(`<text class="ink" x="20" y="20" style="font:700 14px var(--ui)">Encoder (runs once)</text>`);
      SRC.forEach((w, j) => {
        p.push(`<g class="p-slate"><rect class="pf" x="${ex[j] - 32}" y="226" width="64" height="26" rx="6"/><text class="ink" x="${ex[j]}" y="244" text-anchor="middle">${w}</text></g>`);
        p.push(`<line x1="${ex[j]}" y1="224" x2="${ex[j]}" y2="186" style="stroke:var(--ink-2);stroke-width:1.3"/>`);
      });
      p.push(`<g class="p-purple${encOn ? (k === 1 ? ' on' : '') : ' off'}"><rect class="pf" x="22" y="140" width="236" height="44" rx="8"/><text class="pt" x="140" y="160" text-anchor="middle">encoder × N</text><text class="sm" x="140" y="176" text-anchor="middle">no mask: every source token sees all</text></g>`);
      SRC.forEach((w, j) => {
        p.push(`<line x1="${ex[j]}" y1="138" x2="${ex[j]}" y2="${zy + 26}" style="stroke:var(--ink-2);stroke-width:1.3;opacity:${encOn ? 1 : 0.3}"/>`);
        p.push(`<g class="p-purple${encOn ? '' : ' off'}"><rect class="pd" x="${ex[j] - 22}" y="${zy}" width="44" height="24" rx="5" style="opacity:.8"/><text x="${ex[j]}" y="${zy + 17}" text-anchor="middle" style="fill:var(--surface);font-weight:700">z${j + 1}</text></g>`);
      });
      if (step < 0) p.push(`<text class="sm" x="140" y="${zy - 10}" text-anchor="middle">Z: one vector per source token</text>`);
      // decoder
      const dx = [400, 476, 552, 628];
      p.push(`<text class="ink" x="370" y="20" style="font:700 14px var(--ui)">Decoder (once per output token)</text>`);
      DIN.forEach((w, j) => {
        const vis = step >= j;
        p.push(`<g class="p-slate${vis ? '' : ' off'}"><rect class="pf" x="${dx[j] - 32}" y="226" width="64" height="26" rx="6" style="${vis ? '' : 'stroke-dasharray:4 3'}"/><text class="ink" x="${dx[j]}" y="244" text-anchor="middle">${esc(w)}</text></g>`);
      });
      p.push(`<g class="p-blue${step >= 0 ? ' on' : ' off'}"><rect class="pf" x="364" y="140" width="300" height="44" rx="8"/><text class="pt" x="514" y="160" text-anchor="middle">decoder × N</text><text class="sm" x="514" y="176" text-anchor="middle">causal self-attention, cross-attention, FFN</text></g>`);
      if (step >= 0) {
        const xq = dx[step];
        p.push(`<line x1="${xq}" y1="224" x2="${xq}" y2="186" style="stroke:var(--ink-2);stroke-width:1.5"/>`);
        // cross-attention: arcs from the decoder over the top into z1..z3, thickness = weight
        Wc[step].forEach((v, j) => {
          p.push(`<g class="p-gold"><path class="ps" d="M${372 + j * 10},140 C${372 + j * 10},${44 - j * 4} ${ex[j]},${44 - j * 4} ${ex[j]},${zy - 2}" style="stroke-width:${(1 + 9 * v).toFixed(1)};opacity:${(0.25 + 0.75 * v).toFixed(2)}"/></g>`);
          p.push(`<g class="p-gold"><text class="pt" x="${ex[j] + 25}" y="${zy + 17}" style="font-size:12.5px;font-weight:700">${v.toFixed(2)}</text></g>`);
        });
        p.push(`<g class="p-gold"><text class="pt" x="300" y="50" text-anchor="middle" style="font-size:12.5px;font-weight:700">cross-attention</text></g>`);
        p.push(`<line x1="${xq}" y1="138" x2="${xq}" y2="108" style="stroke:var(--ink-2);stroke-width:1.5"/>`);
      }
      // output tokens
      OUT.forEach((w, j) => {
        const vis = step >= j, cur = step === j;
        p.push(`<g class="p-green${vis ? (cur ? ' on' : '') : ' off'}"><rect class="pf" x="${dx[j] - 32}" y="76" width="64" height="30" rx="6" style="${vis ? '' : 'stroke-dasharray:4 3'}"/><text class="${vis ? 'pt' : 'sm'}" x="${dx[j]}" y="96" text-anchor="middle" style="font-size:14px;font-weight:700">${vis ? esc(w) : '?'}</text></g>`);
        if (j < 3 && vis) p.push(`<path d="M${dx[j] + 32},91 C${dx[j] + 60},91 ${dx[j] + 20},214 ${dx[j + 1] - 20},224" style="fill:none;stroke:var(--ink-2);stroke-width:1;stroke-dasharray:3 3;opacity:.6"/>`);
      });
      p.push(`<text class="sm" x="514" y="${zy - 30}" text-anchor="middle">written so far: ${step >= 0 ? esc(OUT.slice(0, step + 1).join(' ')) : '(nothing yet)'}</text>`);
      svg.innerHTML = p.join('');
      say.innerHTML = SAY[k];
      $('.c11-gn-st').textContent = `step ${k + 1} of ${STEPS} · weights: softmax of hand-set scores`;
      $('[data-a=prev]').disabled = k === 0;
      $('[data-a=next]').disabled = k === STEPS - 1;
    }
    function stop() { if (timer) { clearInterval(timer); timer = 0; } playB.textContent = k === STEPS - 1 ? 'Replay' : 'Play'; }
    function play() {
      stop();
      if (reduced()) { k = STEPS - 1; draw(); stop(); return; }
      if (k === STEPS - 1) k = 0;
      draw(); playB.textContent = 'Pause';
      timer = setInterval(() => {
        if (!el.offsetParent) { stop(); return; }
        if (k < STEPS - 1) { k++; draw(); }
        if (k === STEPS - 1) stop();
      }, 2200);
    }
    $('[data-a=prev]').addEventListener('click', () => { stop(); if (k > 0) k--; draw(); stop(); });
    $('[data-a=next]').addEventListener('click', () => { stop(); if (k < STEPS - 1) k++; draw(); stop(); });
    playB.addEventListener('click', () => { if (timer) stop(); else play(); });
    draw(); stop();
    let started = false;
    const intro = () => { if (started) return; started = true; if (!reduced()) { k = 0; play(); } };
    seen = whenSeen(el, intro);
    return {
      redraw: draw,
      onSlide() { draw(); if (!started) intro(); },
      destroy() { stop(); if (seen) seen.disconnect(); }
    };
  };
})();
