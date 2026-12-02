/* Chapter 11 (Transformers and large language models), first widget file: Section 11.1.
   c11next    a next-token machine: context -> scores -> probabilities -> pick -> append, step by step
   c11pipe    the road map of the chapter: text -> tokens -> IDs -> vectors -> blocks -> next-token probabilities
   c11bpe     byte-pair encoding, one merge at a time, on a four-word corpus; tokenize your own word
   c11lookup  the embedding lookup: token ID -> one-hot row -> row of E -> row of X
   c11embed   a map of toy word embeddings (computed in tools/figures/fig111.py): neighbors and analogies
   Contract: Widgets.NAME(el, ctx) -> { redraw(), onSlide?(), destroy?() }
   Steppers keep a fixed height in every state. Animations play once when first seen, have Replay or Play,
   and jump to the end state when the reader prefers reduced motion. Pure logic is in W.c11lib (node-testable). */
(function () {
  'use strict';
  const root = typeof window !== 'undefined' ? window : globalThis;
  const W = (root.Widgets = root.Widgets || {});
  let uid = 0;
  const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  /* ---------------- pure logic ---------------- */
  function softmax(z) { const m = Math.max(...z), e = z.map(v => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0); return e.map(v => v / s); }
  // Byte-pair encoding. words: [{sym: ['l','o','w','_'], n: 5}, ...]. Ties: the pair met first, scanning the corpus in order.
  function pairCounts(words) {
    const m = new Map();
    for (const w of words) for (let i = 0; i + 1 < w.sym.length; i++) {
      const k = w.sym[i] + '\u0001' + w.sym[i + 1];
      m.set(k, (m.get(k) || 0) + w.n);
    }
    return [...m.entries()].map(([k, n], order) => ({ a: k.split('\u0001')[0], b: k.split('\u0001')[1], n, order }))
      .sort((p, q) => q.n - p.n || p.order - q.order);
  }
  function mergeWord(sym, a, b) {
    const out = [];
    for (let i = 0; i < sym.length; i++) {
      if (i + 1 < sym.length && sym[i] === a && sym[i + 1] === b) { out.push(a + b); i++; } else out.push(sym[i]);
    }
    return out;
  }
  function bpeTrain(corpus, k) {   // corpus: [[word, count]] -> {merges, states[]} with states[j] = words after j merges
    let words = corpus.map(([w, n]) => ({ w, n, sym: [...w, '_'] }));
    const states = [words], merges = [];
    for (let j = 0; j < k; j++) {
      const pc = pairCounts(words);
      if (!pc.length) break;
      const { a, b, n } = pc[0];
      merges.push({ a, b, n });
      words = words.map(x => ({ ...x, sym: mergeWord(x.sym, a, b) }));
      states.push(words);
    }
    return { merges, states };
  }
  function bpeEncode(word, merges) { let s = [...word, '_']; for (const { a, b } of merges) s = mergeWord(s, a, b); return s; }
  function cosine(u, v) { let d = 0, a = 0, b = 0; for (let i = 0; i < u.length; i++) { d += u[i] * v[i]; a += u[i] * u[i]; b += v[i] * v[i]; } return d / Math.sqrt(a * b); }
  W.c11lib = { softmax, pairCounts, mergeWord, bpeTrain, bpeEncode, cosine };
  if (typeof document === 'undefined') return;

  const G = () => root.GD;
  const reduced = () => (G() && G().reducedMotion) ? G().reducedMotion() : false;
  function whenSeen(el, cb) {
    if (!('IntersectionObserver' in root)) { cb(); return { disconnect() {} }; }
    const io = new IntersectionObserver(es => { if (es.some(e => e.isIntersecting)) { io.disconnect(); cb(); } }, { threshold: 0.35 });
    io.observe(el);
    return io;
  }
  const PAL = ['p-blue', 'p-teal', 'p-gold', 'p-green', 'p-purple', 'p-orange', 'p-rose', 'p-slate'];

  if (!document.getElementById('c11a-style')) {
    const st = document.createElement('style'); st.id = 'c11a-style';
    st.textContent = `
.c11-wrap { padding: .8em .9em; display: grid; gap: .6em; }
.c11-wrap svg { width: 100%; height: auto; display: block; }
.c11-msg { font: 400 .86em/1.45 var(--ui); background: var(--sunk); border-radius: 8px; padding: .5em .75em; display: grid; }
.c11-msg > div { grid-area: 1 / 1; visibility: hidden; }
.c11-msg > div.on { visibility: visible; }
.c11-msg b { color: var(--ink); }
.c11-row { display: flex; flex-wrap: wrap; gap: .4em .8em; align-items: center; font: 600 .82em var(--ui); }
.c11-chip { display: inline-block; font: 600 .95em var(--mono); white-space: pre; padding: .12em .38em; border-radius: 6px; background: var(--ps); border: 1.5px solid var(--pc); color: var(--ink); }
.c11-chip.new { box-shadow: 0 0 0 3px var(--ps); }
.c11-svgt { font: 600 13px var(--ui); fill: var(--ink); }
.c11-svgt.s { font: 500 11.5px var(--ui); fill: var(--ink-2); }
.c11-svgt.m { font: 600 12.5px var(--mono); }
.c11-dim { opacity: .28; transition: opacity .3s; }
.c11-on { opacity: 1; transition: opacity .3s; }
.c11-bpe { display: grid; grid-template-columns: minmax(0, 1.35fr) minmax(0, 1fr); gap: .7em; }
.c11-bpe .words { display: grid; gap: .35em; align-content: start; }
.c11-bpe .wrow { display: flex; gap: .22em; align-items: center; flex-wrap: wrap; min-height: 1.9em; }
.c11-bpe .wrow em { font: 600 .8em var(--ui); color: var(--ink-2); font-style: normal; min-width: 2.6em; }
.c11-bpe table { border-collapse: collapse; font: 500 .8em var(--ui); width: 100%; }
.c11-bpe td, .c11-bpe th { padding: .18em .4em; border-bottom: 1px solid var(--line); text-align: left; }
.c11-bpe td { height: 2.05em; box-sizing: border-box; }
.c11-bpe .wrow { flex-wrap: nowrap; }
.c11-bpe th { font-weight: 700; color: var(--ink-2); }
.c11-bpe tr.top td { background: var(--p-gold-soft); font-weight: 700; }
.c11-wrap .ml { font: 500 .78em/1.5 var(--mono); color: var(--ink-2); height: 6.2em; overflow: hidden; }
.c11-try { display: flex; gap: .5em; align-items: center; flex-wrap: wrap; font: 600 .82em var(--ui); min-height: 2.3em; }
.c11-try input { font: 600 1em var(--mono); width: 9em; padding: .25em .4em; border: 1px solid var(--line); border-radius: 6px; background: var(--surface); color: var(--ink); }
.c11-emb { display: grid; grid-template-columns: minmax(0, 1.5fr) minmax(0, 1fr); gap: .7em; align-items: start; }
.c11-emb svg text { cursor: pointer; }
.c11-emb .side { display: grid; gap: .5em; font: 500 .82em/1.45 var(--ui); }
.c11-emb .side select { font: 600 .95em var(--mono); padding: .15em .2em; border-radius: 6px; border: 1px solid var(--line); background: var(--surface); color: var(--ink); }
.c11-emb .res { background: var(--sunk); border-radius: 8px; padding: .5em .7em; height: 9.6em; overflow: hidden; }
.c11-emb .res table { border-collapse: collapse; width: 100%; }
.c11-emb .res td { padding: .1em .3em; font: 600 .95em var(--mono); }
.c11-emb .res td.n { text-align: right; color: var(--ink-2); }
@media (max-width: 640px) { .c11-bpe, .c11-emb { grid-template-columns: 1fr; } }
`;
    document.head.appendChild(st);
  }

  /* ====================================================================
     c11next: a next-token machine, one token at a time
     ==================================================================== */
  // Illustration only: hand-picked scores (logits) for five candidates at each step; softmax over these five.
  const NEXT = [
    { c: [['␣blue', 3.2], ['␣clear', 2.0], ['␣dark', 1.6], ['␣grey', 1.2], ['␣falling', 0.2]] },
    { c: [['␣today', 2.4], ['.', 2.2], ['␣and', 1.9], [',', 1.5], ['␣again', 0.3]] },
    { c: [['.', 3.0], [',', 1.6], ['␣and', 1.3], ['!', 0.9], ['␣but', 0.6]] },
    { c: [['⟨end⟩', 3.1], ['␣The', 1.5], ['␣It', 1.2], ['␣We', 0.7], ['␣Rain', 0.1]] }
  ];
  W.c11next = function (el) {
    const start = ['The', '␣sky', '␣is'];
    const n = NEXT.length, BW = 300, X0 = 330, rowH = 30;
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'A next-token machine')}</b><span class="mini">illustration: made-up scores, not a real model</span></div>
      <div class="c11-wrap">
        <div class="c11-row" style="min-height:2.2em"><span>Context:</span><span class="ctx" style="display:flex;flex-wrap:wrap;gap:.25em"></span></div>
        <svg viewBox="0 0 720 196" role="img" aria-label="The context goes into a language model, which gives a score to every candidate next token. A softmax turns the scores into probabilities, shown as bars. The most likely token is picked and appended to the context.">
          <g class="p-purple"><rect x="8" y="48" width="150" height="96" rx="14" style="fill:var(--ps);stroke:var(--pc);stroke-width:2"/>
          <text class="c11-svgt" x="83" y="90" text-anchor="middle">Language</text><text class="c11-svgt" x="83" y="108" text-anchor="middle">model</text></g>
          <path d="M162,96 C220,96 230,96 268,96" style="fill:none;stroke:var(--ink-2);stroke-width:2"/><path d="M268,90 L280,96 L268,102 z" style="fill:var(--ink-2)"/>
          <text class="c11-svgt s" x="218" y="86" text-anchor="middle">scores → softmax</text>
          <g class="bars"></g>
        </svg>
        <div class="c11-msg"></div>
        <div class="btns"><button class="btn" data-a="reset">Reset</button><button class="btn" data-a="step">Next token</button><button class="btn primary" data-a="play">Play</button></div>
      </div>`;
    const $ = s => el.querySelector(s);
    const msgs = [];
    msgs.push('Start: the model reads the context <b>The sky is</b> and scores every token in its vocabulary.');
    NEXT.forEach((s, i) => {
      const p = softmax(s.c.map(c => c[1]));
      msgs.push(`Step ${i + 1}: highest probability is <b>${esc(s.c[0][0])}</b> at ${(p[0] * 100).toFixed(0)} %. It is appended, and the longer context goes back in.`);
    });
    msgs.push('Done: the end token was picked, so generation stops. Every word came from the same loop.');
    $('.c11-msg').innerHTML = msgs.map(m => `<div>${m}</div>`).join('');
    let cur = 0, timer = 0, seen = null;   // cur = number of tokens appended (0..n)
    function bars(k) {   // probabilities for step k (0..n-1); picked shown when the step has been taken
      if (k >= n) return '';
      const s = NEXT[k], p = softmax(s.c.map(c => c[1]));
      return s.c.map((c, i) => {
        const y = 14 + i * rowH, w = Math.max(2, p[i] * BW), pick = i === 0;
        return `<g class="${pick ? 'p-green' : 'p-slate'}"><text class="c11-svgt m" x="${X0 + 72}" y="${y + 17}" text-anchor="end">${esc(c[0])}</text>
          <rect x="${X0 + 80}" y="${y + 3}" width="${w.toFixed(1)}" height="${rowH - 9}" rx="4" style="fill:var(--ps);stroke:var(--pc);stroke-width:${pick ? 2.4 : 1.4}"/>
          <text class="c11-svgt s" x="${X0 + 86 + w}" y="${y + 17}">${(p[i] * 100).toFixed(0)} %</text></g>`;
      }).join('');
    }
    function show(i) {
      cur = Math.max(0, Math.min(n + 1, i));
      const toks = start.concat(NEXT.slice(0, Math.min(cur, n)).map(s => s.c[0][0]));
      $('.ctx').innerHTML = toks.map((t, k) => `<span class="c11-chip ${k >= start.length ? 'p-green' + (k === toks.length - 1 && cur > 0 ? ' new' : '') : 'p-blue'}">${esc(t)}</span>`).join('');
      $('.bars').innerHTML = bars(Math.min(cur, n - 1));
      [...el.querySelectorAll('.c11-msg > div')].forEach((d, k) => d.classList.toggle('on', k === cur));
      $('[data-a=step]').disabled = cur >= n + 1;
    }
    function stop() { clearInterval(timer); timer = 0; $('[data-a=play]').textContent = 'Play'; }
    function play() {
      if (timer) { stop(); return; }
      if (reduced()) { show(n + 1); return; }
      if (cur >= n + 1) show(0);
      $('[data-a=play]').textContent = 'Pause';
      timer = setInterval(() => { if (!el.offsetParent) { stop(); return; } if (cur >= n + 1) stop(); else show(cur + 1); }, 1500);
    }
    $('[data-a=reset]').onclick = () => { stop(); show(0); };
    $('[data-a=step]').onclick = () => { stop(); show(cur + 1); };
    $('[data-a=play]').onclick = play;
    show(n + 1);
    seen = whenSeen(el, () => { if (!reduced()) { show(0); play(); } });
    // a slide may open after the animation was cut short off-screen: resume it (onSlide can fire several times)
    const LAST = el.querySelectorAll('.c11-msg > div').length - 1;
    return { redraw() {}, onSlide() { if (!timer && !reduced() && cur < LAST) play(); }, destroy() { stop(); seen && seen.disconnect(); } };
  };

  /* ====================================================================
     c11pipe: the road map, stage by stage
     ==================================================================== */
  W.c11pipe = function (el) {
    const S = [
      { t: 'Text', s: 'a string', sec: '', c: 'p-slate' },
      { t: 'Tokens', s: 'pieces of text', sec: '11.1', c: 'p-blue' },
      { t: 'Token IDs', s: 'integers', sec: '11.1', c: 'p-teal' },
      { t: 'Vectors', s: 'embedding + position', sec: '11.1, 11.4', c: 'p-gold' },
      { t: 'Transformer', s: 'L blocks of attention', sec: '11.2–11.6', c: 'p-purple' },
      { t: 'Next token', s: 'probabilities', sec: '11.7, 11.9', c: 'p-green' }
    ];
    const MSG = [
      'The input is plain text. A computer can store it, but a neural network needs numbers.',
      '<b>Tokenize</b>: cut the text into pieces from a fixed vocabulary. Here three tokens; the space belongs to the token after it.',
      '<b>Look up IDs</b>: each token is replaced by its row number in the vocabulary. (These IDs are made up.)',
      '<b>Embed</b>: each ID selects a learned vector, one row of the embedding matrix. A position signal is added (11.4).',
      '<b>Transform</b>: blocks of attention and small networks let every vector take in information from the others, layer after layer.',
      '<b>Predict</b>: the last vector is turned into a score per vocabulary token, and a softmax gives probabilities for the next token.'
    ];
    const cw = 112, gap = 6, top = 26;
    const box = (i) => {
      const x = 4 + i * (cw + gap), st = S[i];
      let inner = '';
      if (i === 0) inner = `<text class="c11-svgt m" x="${x + cw / 2}" y="${top + 72}" text-anchor="middle">"The sky is"</text>`;
      if (i === 1) inner = ['The', '␣sky', '␣is'].map((t, k) => `<g class="p-blue"><rect x="${x + 22}" y="${top + 34 + k * 30}" width="68" height="24" rx="5" style="fill:var(--ps);stroke:var(--pc);stroke-width:1.5"/><text class="c11-svgt m" x="${x + 56}" y="${top + 51 + k * 30}" text-anchor="middle">${t}</text></g>`).join('');
      if (i === 2) inner = ['1820', '7342', '318'].map((t, k) => `<text class="c11-svgt m" x="${x + cw / 2}" y="${top + 51 + k * 30}" text-anchor="middle">${t}</text>`).join('');
      if (i === 3) {
        const vals = [[.8, -.3, .5, -.9, .2, .6], [-.4, .9, .1, .3, -.7, .2], [.3, .2, -.8, .6, .5, -.2]];
        inner = vals.map((r, k) => r.map((v, j) => `<rect x="${x + 11 + j * 15}" y="${top + 36 + k * 30}" width="13" height="22" rx="2" style="fill:${v > 0 ? 'var(--p-gold)' : 'var(--p-blue)'};opacity:${(0.25 + Math.abs(v) * 0.75).toFixed(2)}"/>`).join('')).join('');
      }
      if (i === 4) {
        const ys = [top + 47, top + 77, top + 107];
        let l = '';
        ys.forEach((a, p) => ys.forEach((b, q) => { if (p < q) l += `<path d="M${x + 30},${a} C${x + 60},${a} ${x + 60},${b} ${x + 30},${b}" style="fill:none;stroke:var(--p-purple);stroke-width:1.6;opacity:.7"/>`; }));
        inner = l + ys.map(y => `<circle cx="${x + 30}" cy="${y}" r="7" style="fill:var(--p-purple-soft);stroke:var(--p-purple);stroke-width:1.8"/>`).join('') + `<text class="c11-svgt" x="${x + 84}" y="${top + 82}" text-anchor="middle">× L</text>`;
      }
      if (i === 5) {
        const P = [['blue', .59], ['clear', .18], ['dark', .12]];
        inner = P.map(([t, p], k) => `<g class="${k ? 'p-slate' : 'p-green'}"><text class="c11-svgt m" x="${x + 44}" y="${top + 52 + k * 30}" text-anchor="end" style="font-size:11px">${t}</text><rect x="${x + 48}" y="${top + 40 + k * 30}" width="${(p * 90).toFixed(0)}" height="16" rx="3" style="fill:var(--ps);stroke:var(--pc);stroke-width:1.4"/></g>`).join('');
      }
      return `<g class="stg" data-i="${i}"><g class="${st.c}"><rect x="${x}" y="${top}" width="${cw}" height="122" rx="12" style="fill:var(--surface);stroke:var(--pc);stroke-width:2"/>
        <text class="c11-svgt" x="${x + cw / 2}" y="${top - 8}" text-anchor="middle" style="fill:var(--pc)">${st.t}</text></g>${inner}
        <text class="c11-svgt s" x="${x + cw / 2}" y="${top + 142}" text-anchor="middle">${st.s}</text>
        <text class="c11-svgt s" x="${x + cw / 2}" y="${top + 158}" text-anchor="middle" style="font-weight:700">${st.sec ? 'Section ' + st.sec : ''}</text></g>` +
        (i < S.length - 1 ? `<path class="stg" data-i="${i + 1}" d="M${x + cw},${top + 61} l${gap},0" style="stroke:var(--ink-2);stroke-width:2"/>` : '');
    };
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'From text to the next token')}</b><span class="mini">the road map of this chapter</span></div>
      <div class="c11-wrap">
        <svg viewBox="0 0 716 192" role="img" aria-label="Six stages from left to right: text, tokens, token IDs, vectors, transformer blocks, and next-token probabilities, each labeled with the section of this chapter that explains it.">${S.map((_, i) => box(i)).join('')}</svg>
        <div class="c11-msg">${MSG.map(m => `<div>${m}</div>`).join('')}</div>
        <div class="btns"><button class="btn" data-a="prev">Previous</button><button class="btn" data-a="next">Next</button><button class="btn primary" data-a="play">Play</button></div>
      </div>`;
    const $ = s => el.querySelector(s);
    let cur = S.length - 1, timer = 0, seen = null;
    function show(i) {
      cur = Math.max(0, Math.min(S.length - 1, i));
      el.querySelectorAll('.stg').forEach(g => g.setAttribute('class', 'stg ' + (+g.dataset.i <= cur ? 'c11-on' : 'c11-dim')));
      [...el.querySelectorAll('.c11-msg > div')].forEach((d, k) => d.classList.toggle('on', k === cur));
      $('[data-a=prev]').disabled = cur <= 0; $('[data-a=next]').disabled = cur >= S.length - 1;
    }
    function stop() { clearInterval(timer); timer = 0; $('[data-a=play]').textContent = 'Play'; }
    function play() {
      if (timer) { stop(); return; }
      if (reduced()) { show(S.length - 1); return; }
      if (cur >= S.length - 1) show(0);
      $('[data-a=play]').textContent = 'Pause';
      timer = setInterval(() => { if (!el.offsetParent) { stop(); return; } if (cur >= S.length - 1) stop(); else show(cur + 1); }, 1700);
    }
    $('[data-a=prev]').onclick = () => { stop(); show(cur - 1); };
    $('[data-a=next]').onclick = () => { stop(); show(cur + 1); };
    $('[data-a=play]').onclick = play;
    show(S.length - 1);
    seen = whenSeen(el, () => { if (!reduced()) { show(0); play(); } });
    // a slide may open after the animation was cut short off-screen: resume it (onSlide can fire several times)
    const LAST = el.querySelectorAll('.c11-msg > div').length - 1;
    return { redraw() {}, onSlide() { if (!timer && !reduced() && cur < LAST) play(); }, destroy() { stop(); seen && seen.disconnect(); } };
  };

  /* ====================================================================
     c11bpe: byte-pair encoding, merge by merge
     ==================================================================== */
  W.c11bpe = function (el) {
    const CORPUS = [['low', 5], ['lower', 2], ['newest', 6], ['widest', 3]];   // the example of Sennrich et al. (2016)
    const K = 10, run = bpeTrain(CORPUS, K), id = 'c11bpe' + (++uid);
    const colorOf = new Map();
    const col = t => { if (t.length === 1) return 'p-slate'; if (!colorOf.has(t)) colorOf.set(t, PAL[colorOf.size % 7]); return colorOf.get(t); };
    run.merges.forEach(m => col(m.a + m.b));
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Byte-pair encoding')}</b><span class="mini">corpus: low ×5, lower ×2, newest ×6, widest ×3 · _ marks the end of a word</span></div>
      <div class="c11-wrap">
        <div class="c11-bpe">
          <div class="words"></div>
          <div><table><thead><tr><th>Most frequent adjacent pairs</th><th>count</th></tr></thead><tbody class="pc"></tbody></table></div>
        </div>
        <div class="ml"></div>
        <div class="c11-try"><label for="${id}">Tokenize a new word:</label><input id="${id}" value="lowest" maxlength="14" spellcheck="false" autocomplete="off"><span class="out" style="display:flex;gap:.2em;flex-wrap:wrap"></span></div>
        <div class="btns"><button class="btn" data-a="reset">Reset</button><button class="btn" data-a="prev">Undo merge</button><button class="btn primary" data-a="next">Merge the top pair</button></div>
      </div>`;
    const $ = s => el.querySelector(s);
    let j = 0;
    const chips = sym => sym.map(t => `<span class="c11-chip ${col(t)}">${esc(t)}</span>`).join('');
    function show(k) {
      j = Math.max(0, Math.min(run.merges.length, k));
      const words = run.states[j];
      $('.words').innerHTML = words.map(w => `<div class="wrow"><em>×${w.n}</em>${chips(w.sym)}</div>`).join('');
      const pc = pairCounts(words).slice(0, 5);
      $('.pc').innerHTML = pc.map((p, i) => `<tr class="${i === 0 ? 'top' : ''}"><td><span class="c11-chip ${col(p.a)}">${esc(p.a)}</span> + <span class="c11-chip ${col(p.b)}">${esc(p.b)}</span></td><td>${p.n}</td></tr>`).join('') +
        Array.from({ length: 5 - pc.length }, () => '<tr><td>&nbsp;</td><td></td></tr>').join('');
      const vocab = new Set(); run.states[0].forEach(w => w.sym.forEach(s => vocab.add(s)));
      run.merges.slice(0, j).forEach(m => vocab.add(m.a + m.b));
      const nt = words.reduce((a, w) => a + w.sym.length * w.n, 0);
      $('.ml').innerHTML = `<b>Merges learned (${j}):</b> ${j ? run.merges.slice(0, j).map((m, i) => `${i + 1}. ${esc(m.a)} + ${esc(m.b)} → ${esc(m.a + m.b)}`).join(' · ') : 'none yet: every character is its own token.'}<br>` +
        `<b>Vocabulary:</b> ${vocab.size} tokens · <b>corpus length:</b> ${nt} tokens (it was ${run.states[0].reduce((a, w) => a + w.sym.length * w.n, 0)})`;
      tryWord();
      $('[data-a=prev]').disabled = j <= 0; $('[data-a=next]').disabled = j >= run.merges.length;
    }
    function tryWord() {
      const w = ($('#' + id).value || '').toLowerCase().replace(/[^a-z]/g, '');
      $('.out').innerHTML = w ? chips(bpeEncode(w, run.merges.slice(0, j))) : '';
    }
    $('#' + id).addEventListener('input', tryWord);
    $('[data-a=reset]').onclick = () => show(0);
    $('[data-a=prev]').onclick = () => show(j - 1);
    $('[data-a=next]').onclick = () => show(j + 1);
    show(0);
    return { redraw() {}, onSlide() {}, destroy() {} };
  };

  /* ====================================================================
     c11lookup: embedding lookup = one-hot times E = one row of E
     ==================================================================== */
  W.c11lookup = function (el) {
    const V = ['⟨end⟩', 'the', 'sky', 'is', 'blue', 'grass', 'green', 'a', 'cat', 'sleeps'];
    const d = 6, sent = [1, 2, 3, 4];
    // A fixed small table (seeded pseudo-random, one decimal) standing in for learned values.
    let s = 7; const rnd = () => { s = (s * 16807) % 2147483647; return s / 2147483647; };
    const E = V.map(() => Array.from({ length: d }, () => Math.round((rnd() * 2 - 1) * 10) / 10));
    const cell = 19, ex = 300, ey = 28, xx = 520;
    const heat = v => `fill:${v >= 0 ? 'var(--p-gold)' : 'var(--p-blue)'};opacity:${(0.18 + Math.abs(v) * 0.82).toFixed(2)}`;
    let svg = `<text class="c11-svgt" x="${ex + d * cell / 2}" y="20" text-anchor="middle">embedding matrix E (${V.length} × ${d})</text>`;
    V.forEach((t, r) => {
      svg += `<text class="c11-svgt m vl" data-r="${r}" x="${ex - 34}" y="${ey + r * cell + 14}" text-anchor="end">${esc(t)}</text><text class="c11-svgt s" x="${ex - 8}" y="${ey + r * cell + 14}" text-anchor="end">${r}</text>`;
      E[r].forEach((v, c) => { svg += `<rect x="${ex + c * cell}" y="${ey + r * cell}" width="${cell - 2}" height="${cell - 2}" rx="3" style="${heat(v)}"/>`; });
    });
    svg += `<rect class="hl" x="${ex - 3}" y="0" width="${d * cell + 4}" height="${cell + 2}" rx="5" style="fill:none;stroke:var(--p-green);stroke-width:3"/>`;
    svg += `<text class="c11-svgt" x="${xx + d * cell / 2 - 10}" y="20" text-anchor="middle">X (one row per token)</text>`;
    sent.forEach((id, k) => {
      svg += `<text class="c11-svgt m xr" data-k="${k}" x="${xx - 8}" y="${ey + 2 * cell + k * cell + 14}" text-anchor="end">${esc(V[id])}</text>`;
      E[id].forEach((v, c) => { svg += `<rect class="xr" data-k="${k}" x="${xx + c * cell}" y="${ey + 2 * cell + k * cell}" width="${cell - 2}" height="${cell - 2}" rx="3" style="${heat(v)}"/>`; });
    });
    svg += `<path class="arr" d="" style="fill:none;stroke:var(--p-green);stroke-width:2.4;stroke-dasharray:5 4"/>`;
    // one-hot column on the left
    svg += `<text class="c11-svgt" x="70" y="20" text-anchor="middle">one-hot vector</text>`;
    V.forEach((_, r) => { svg += `<rect class="oh" data-r="${r}" x="58" y="${ey + r * cell}" width="${cell - 2}" height="${cell - 2}" rx="3" style="fill:var(--sunk);stroke:var(--line)"/><text class="c11-svgt m ohv" data-r="${r}" x="69" y="${ey + r * cell + 13}" text-anchor="middle" style="font-size:10.5px">0</text>`; });
    svg += `<text class="c11-svgt" x="150" y="${ey + 4.6 * cell}" text-anchor="middle" style="font-size:20px">×</text>`;
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Embedding lookup')}</b><span class="mini">vocabulary of 10 tokens, d = ${d} (numbers are placeholders for learned values)</span></div>
      <div class="c11-wrap">
        <svg viewBox="0 0 680 222" role="img" aria-label="A token's one-hot vector multiplied by the embedding matrix picks out one row of the matrix, which becomes that token's row in the input matrix X.">${svg}</svg>
        <div class="c11-msg">${sent.map((id, k) => `<div>Token ${k + 1}, <b>${esc(V[id])}</b>, has ID ${id}. Its one-hot vector has a single 1 in position ${id}, so multiplying it by E keeps row ${id} and nothing else:  [${E[id].map(v => v.toFixed(1)).join(', ')}].</div>`).join('')}<div>All four rows are in place: X is a 4 × ${d} matrix, one learned vector per token. No multiplication is done in practice; the row is read directly.</div></div>
        <div class="btns" style="align-items:center"><span class="sent" style="display:flex;gap:.25em;margin-right:auto"></span><button class="btn" data-a="prev">Previous</button><button class="btn primary" data-a="next">Next token</button></div>
      </div>`;
    const $ = q => el.querySelector(q);
    let k = sent.length;
    function show(i) {
      k = Math.max(0, Math.min(sent.length, i));
      const id = k < sent.length ? sent[k] : -1;
      $('.sent').innerHTML = sent.map((t, q) => `<span class="c11-chip ${q === k ? 'p-green new' : 'p-blue'}">${esc(V[t])}</span>`).join('');
      el.querySelectorAll('.oh').forEach(r => r.style.fill = +r.dataset.r === id ? 'var(--p-green-soft)' : 'var(--sunk)');
      el.querySelectorAll('.ohv').forEach(r => { r.textContent = +r.dataset.r === id ? '1' : '0'; r.style.fill = +r.dataset.r === id ? 'var(--p-green)' : 'var(--ink-2)'; });
      el.querySelectorAll('.vl').forEach(r => r.style.fill = +r.dataset.r === id ? 'var(--p-green)' : 'var(--ink)');
      const hl = $('.hl'); hl.style.display = id < 0 ? 'none' : ''; if (id >= 0) hl.setAttribute('y', ey + id * cell - 2);
      el.querySelectorAll('.xr').forEach(r => r.style.visibility = +r.dataset.k <= (id < 0 ? sent.length : k) ? 'visible' : 'hidden');
      $('.arr').setAttribute('d', id < 0 ? '' : `M${ex + d * cell + 4},${ey + id * cell + 10} C${ex + d * cell + 60},${ey + id * cell + 10} ${xx - 60},${ey + 2 * cell + k * cell + 10} ${xx - 52},${ey + 2 * cell + k * cell + 10}`);
      [...el.querySelectorAll('.c11-msg > div')].forEach((dv, q) => dv.classList.toggle('on', q === k));
      $('[data-a=prev]').disabled = k <= 0; $('[data-a=next]').disabled = k >= sent.length;
    }
    $('[data-a=prev]').onclick = () => show(k - 1);
    $('[data-a=next]').onclick = () => show(k + 1);
    show(0);
    return { redraw() {}, onSlide() {}, destroy() {} };
  };

  /* ====================================================================
     c11embed: a map of toy embeddings, nearest neighbors and analogies
     ==================================================================== */
  // Computed by tools/figures/fig111.py: PPMI + SVD (24 dims) on a 1,602-token synthetic corpus; map by t-SNE, clusters spread.
  const EMB = {"w":["king","queen","prince","princess","man","woman","boy","girl","cat","dog","horse","cow","red","blue","green","yellow","one","two","three","four","bread","apple","rice","soup"],"g":["royal","royal","royal","royal","people","people","people","people","animal","animal","animal","animal","color","color","color","color","number","number","number","number","food","food","food","food"],"xy":[[0.728,0.591],[0.982,0.674],[0.827,0.746],[0.891,0.503],[1.0,0.768],[0.803,0.943],[0.963,0.938],[0.833,0.775],[0.0,0.286],[0.169,0.086],[0.129,0.238],[0.036,0.14],[0.673,0.115],[0.562,0.0],[0.414,0.075],[0.539,0.192],[0.354,0.362],[0.358,0.506],[0.46,0.552],[0.271,0.558],[0.419,1.0],[0.472,0.778],[0.392,0.874],[0.264,0.836]],"v":[[0.092,-0.057,0.142,0.015,-0.007,-0.209,0.008,0.532,-0.025,-0.152,0.631,-0.162,0.101,-0.06,-0.35,-0.0,-0.027,0.067,0.041,0.0,0.04,-0.0,-0.0,0.217],[0.08,-0.041,0.135,0.014,-0.011,-0.187,0.01,0.577,-0.026,-0.125,0.657,-0.242,0.142,0.029,-0.204,-0.0,-0.033,0.051,0.035,-0.0,0.041,-0.0,-0.0,0.173],[0.087,-0.053,0.16,0.013,-0.009,-0.213,0.028,0.569,-0.02,-0.111,0.623,-0.274,0.209,-0.03,-0.2,0.0,-0.027,0.061,0.032,-0.0,0.039,-0.0,-0.0,0.164],[0.085,-0.048,0.181,0.012,-0.008,-0.198,0.049,0.483,-0.015,-0.112,0.61,-0.234,0.348,-0.031,-0.274,-0.0,-0.03,0.075,0.038,0.0,0.044,-0.0,-0.0,0.188],[0.094,-0.103,0.042,0.012,-0.053,-0.122,-0.014,0.648,-0.026,0.071,0.611,0.35,-0.033,0.011,-0.138,-0.0,0.011,-0.014,-0.043,-0.0,-0.022,0.0,0.0,-0.126],[0.091,-0.099,0.037,0.011,-0.059,-0.106,-0.014,0.648,-0.027,0.227,0.626,0.246,0.019,0.08,0.006,0.0,0.008,-0.038,-0.048,-0.0,-0.024,0.0,0.0,-0.176],[0.089,-0.083,0.051,0.012,-0.046,-0.126,-0.013,0.671,-0.026,0.215,0.615,0.189,-0.007,0.029,-0.165,-0.0,0.005,-0.037,-0.048,-0.0,-0.014,0.0,0.0,-0.145],[0.099,-0.109,0.045,0.013,-0.056,-0.129,-0.013,0.661,-0.027,0.226,0.64,0.2,0.059,-0.009,-0.035,0.0,0.012,-0.007,-0.034,-0.0,-0.021,0.0,0.0,-0.11],[0.116,-0.054,0.556,-0.011,0.004,0.302,0.584,0.015,-0.243,0.061,0.003,0.024,-0.203,0.0,-0.137,0.0,0.011,-0.117,0.025,0.001,-0.021,-0.0,-0.0,0.32],[0.107,-0.058,0.558,-0.015,0.004,0.299,0.61,-0.01,-0.242,0.01,-0.007,-0.005,-0.002,0.019,0.048,0.0,-0.009,0.097,-0.007,-0.001,0.012,0.0,0.0,-0.374],[0.116,-0.063,0.609,-0.015,0.004,0.328,0.651,-0.016,-0.251,0.018,-0.005,0.0,-0.064,0.005,0.078,0.0,0.004,-0.015,-0.012,0.0,-0.006,-0.0,-0.0,0.083],[0.12,-0.064,0.617,-0.015,0.004,0.325,0.65,-0.011,-0.253,0.013,0.003,-0.002,-0.025,0.003,0.039,-0.0,0.002,-0.002,-0.003,0.0,-0.003,-0.0,-0.0,0.076],[0.112,-0.154,0.259,-0.014,0.009,-0.565,0.257,-0.199,0.667,-0.015,0.026,0.072,-0.064,0.011,0.042,0.0,-0.01,-0.07,-0.019,0.0,0.004,0.0,0.0,-0.097],[0.119,-0.164,0.278,-0.014,0.01,-0.58,0.263,-0.202,0.649,-0.028,0.029,0.055,0.009,-0.079,0.041,-0.0,0.007,-0.017,-0.006,-0.0,-0.002,0.0,0.0,-0.031],[0.128,-0.162,0.4,-0.014,0.013,-0.425,0.398,-0.2,0.532,-0.041,0.064,0.048,0.021,-0.321,0.13,0.0,0.037,-0.046,-0.021,0.0,-0.011,-0.0,0.0,-0.043],[0.117,-0.161,0.274,-0.014,0.01,-0.576,0.263,-0.202,0.656,-0.026,0.029,0.059,-0.004,-0.066,0.045,0.0,0.006,-0.028,-0.009,-0.0,-0.001,-0.0,0.0,-0.044],[0.174,-0.399,-0.114,0.002,-0.449,0.07,0.006,-0.025,0.004,-0.015,-0.014,-0.041,-0.057,-0.089,-0.04,0.0,-0.499,0.52,0.002,-0.001,-0.233,-0.0,0.0,-0.041],[0.265,-0.605,-0.169,0.003,-0.669,0.095,0.009,-0.024,0.007,0.026,-0.008,0.042,-0.042,-0.168,0.073,-0.0,0.154,-0.039,0.021,-0.0,0.081,-0.0,-0.0,0.094],[0.19,-0.44,-0.135,0.002,-0.498,0.111,0.005,-0.035,0.004,-0.09,-0.022,-0.142,0.023,-0.013,-0.152,0.0,0.024,-0.309,-0.086,0.002,0.497,0.0,0.0,-0.295],[0.189,-0.434,-0.129,0.003,-0.503,0.093,0.005,-0.003,0.003,0.027,0.005,0.098,0.08,0.001,0.164,-0.0,0.409,-0.162,0.092,-0.002,-0.357,-0.0,-0.0,0.353],[0.42,0.203,-0.06,-0.471,-0.003,0.005,-0.02,-0.013,-0.01,0.0,0.017,0.001,-0.005,-0.009,-0.018,-0.0,0.001,-0.003,-0.231,0.264,-0.001,0.075,0.648,0.083],[0.42,0.203,-0.06,-0.471,-0.003,0.005,-0.02,-0.013,-0.01,0.0,0.017,0.001,-0.005,-0.009,-0.018,-0.0,0.001,-0.003,-0.231,0.264,-0.001,-0.075,-0.648,0.083],[0.624,0.304,-0.096,-0.686,-0.004,0.01,-0.027,-0.032,-0.012,-0.015,0.019,-0.009,0.034,-0.007,0.098,0.0,-0.0,0.045,-0.098,0.043,-0.001,0.0,0.0,-0.107],[0.417,0.202,-0.06,-0.476,-0.003,0.005,-0.02,-0.013,-0.009,0.001,0.017,0.001,-0.009,-0.008,-0.035,0.0,0.001,-0.028,0.526,-0.519,0.003,-0.0,-0.0,-0.078]]};
  const GROUPC = { royal: 'p-purple', people: 'p-blue', animal: 'p-green', color: 'p-rose', number: 'p-gold', food: 'p-orange' };
  W.c11embed = function (el) {
    const n = EMB.w.length, Wd = 460, Hd = 300, pad = 34, id = 'c11e' + (++uid);
    const P = EMB.xy.map(([a, b]) => [pad + a * (Wd - 2 * pad), pad + (1 - b) * (Hd - 2 * pad)]);
    const opts = sel => EMB.w.map(w => `<option${w === sel ? ' selected' : ''}>${w}</option>`).join('');
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'A map of word embeddings')}</b><span class="mini">24 words · 24-dimensional vectors from a toy corpus · 2-D map, clusters spread for legibility</span></div>
      <div class="c11-wrap"><div class="c11-emb">
        <svg viewBox="0 0 ${Wd} ${Hd}" role="img" aria-label="Twenty-four words placed by their embedding vectors. Words of the same kind form clusters: royalty, people, animals, colors, numbers and food.">
          <rect x="1" y="1" width="${Wd - 2}" height="${Hd - 2}" rx="10" style="fill:var(--surface);stroke:var(--line)"/>
          <g class="lines"></g>
          ${EMB.w.map((w, i) => `<g class="${GROUPC[EMB.g[i]]} pt" data-i="${i}"><circle cx="${P[i][0].toFixed(1)}" cy="${P[i][1].toFixed(1)}" r="5" style="fill:var(--pc)"/><text class="c11-svgt" x="${(P[i][0] + (P[i][0] > Wd * 0.62 ? -7 : 7)).toFixed(1)}" y="${(P[i][1] + 4).toFixed(1)}"${P[i][0] > Wd * 0.62 ? ' text-anchor="end"' : ''} style="fill:var(--pc)">${w}</text></g>`).join('')}
        </svg>
        <div class="side">
          <div class="c1b-seg c11-seg" role="tablist" style="display:inline-flex;border:1px solid var(--line);border-radius:8px;overflow:hidden;width:max-content"><button class="btn on" data-m="nn" style="border-radius:0">Neighbors</button><button class="btn" data-m="an" style="border-radius:0">Analogy</button></div>
          <div class="mnn">Click a word on the map. Its three nearest words by cosine similarity are listed and joined to it.</div>
          <div class="man" style="display:none"><label for="${id}a">Compute</label> <select id="${id}a">${opts('king')}</select> − <select id="${id}b" aria-label="minus">${opts('man')}</select> + <select id="${id}c" aria-label="plus">${opts('woman')}</select></div>
          <div class="res"></div>
        </div>
      </div></div>`;
    const $ = q => el.querySelector(q);
    // place labels greedily: right, left, above or below the point, the first spot that hits no other label or point
    let labelsDone = false;
    function placeLabels() {
      if (labelsDone) return;
      const placed = P.map(([x, y]) => ({ x: x - 6, y: y - 6, width: 12, height: 12 }));
      const hit = (a, b) => a.x < b.x + b.width && b.x < a.x + a.width && a.y < b.y + b.height && b.y < a.y + a.height;
      el.querySelectorAll('.pt text').forEach((t, i) => {
        const [x, y] = P[i];
        const cand = [[x + 7, y + 4, 'start'], [x - 7, y + 4, 'end'], [x, y - 9, 'middle'], [x, y + 17, 'middle']];
        let best = null;
        for (const [cx, cy, an] of cand) {
          t.setAttribute('x', cx.toFixed(1)); t.setAttribute('y', cy.toFixed(1)); t.setAttribute('text-anchor', an);
          let b; try { b = t.getBBox(); } catch (e) { return; }
          if (!b.width) return;                     // not laid out (hidden): try again on redraw
          const inside = b.x > 3 && b.x + b.width < Wd - 3 && b.y > 3 && b.y + b.height < Hd - 3;
          if (inside && !placed.some((q, k) => k !== i && hit(b, q))) { best = b; break; }
          if (!best && inside) best = { b, cx, cy, an };
        }
        if (best && best.cx !== undefined) { t.setAttribute('x', best.cx.toFixed(1)); t.setAttribute('y', best.cy.toFixed(1)); t.setAttribute('text-anchor', best.an); best = best.b; }
        if (best) placed.push(best);
      });
      labelsDone = placed.length > P.length;
    }
    placeLabels();
    let mode = 'nn', sel = EMB.w.indexOf('cat');
    const top3 = (v, excl) => EMB.v.map((u, i) => [i, cosine(u, v)]).filter(([i]) => !excl.includes(i)).sort((a, b) => b[1] - a[1]).slice(0, 3);
    function line(i, j, cls, dash) { return `<line class="${cls}" x1="${P[i][0]}" y1="${P[i][1]}" x2="${P[j][0]}" y2="${P[j][1]}" style="stroke:var(--pc);stroke-width:2;${dash ? 'stroke-dasharray:5 4;' : ''}opacity:.8"/>`; }
    function draw() {
      let L = '', R = '';
      el.querySelectorAll('.pt').forEach(g => g.style.opacity = 1);
      if (mode === 'nn') {
        const nb = top3(EMB.v[sel], [sel]);
        L = nb.map(([j]) => `<g class="${GROUPC[EMB.g[sel]]}">${line(sel, j, '', false)}</g>`).join('');
        R = `<b>Nearest to ${EMB.w[sel]}</b><table>${nb.map(([j, c]) => `<tr><td>${EMB.w[j]}</td><td class="n">cos = ${c.toFixed(2)}</td></tr>`).join('')}</table>` +
          `<span style="font:500 .9em var(--ui);color:var(--ink-2)">Farthest: ${(() => { const f = EMB.v.map((u, i) => [i, cosine(u, EMB.v[sel])]).sort((a, b) => a[1] - b[1])[0]; return `${EMB.w[f[0]]}, cos = ${f[1].toFixed(2)}`; })()}</span>`;
      } else {
        const a = EMB.w.indexOf($('#' + id + 'a').value), b = EMB.w.indexOf($('#' + id + 'b').value), c = EMB.w.indexOf($('#' + id + 'c').value);
        const v = EMB.v[a].map((x, k) => x - EMB.v[b][k] + EMB.v[c][k]);
        const res = top3(v, [a, b, c]);
        L = `<g class="p-slate">${line(b, a, '', true)}</g><g class="p-green">${line(c, res[0][0], '', true)}</g>`;
        R = `<b>${EMB.w[a]} − ${EMB.w[b]} + ${EMB.w[c]} ≈</b><table>${res.map(([j, s]) => `<tr><td>${EMB.w[j]}</td><td class="n">cos = ${s.toFixed(3)}</td></tr>`).join('')}</table>` +
          `<span style="font:500 .9em var(--ui);color:var(--ink-2)">The three input words are left out of the answer.</span>`;
      }
      $('.lines').innerHTML = L; $('.res').innerHTML = R;
    }
    el.querySelectorAll('.pt').forEach(g => g.addEventListener('click', () => { sel = +g.dataset.i; if (mode !== 'nn') setMode('nn'); else draw(); }));
    function setMode(m) {
      mode = m;
      el.querySelectorAll('[data-m]').forEach(b => { const on = b.dataset.m === m; b.classList.toggle('primary', on); b.setAttribute('aria-pressed', on); });
      $('.mnn').style.display = m === 'nn' ? '' : 'none'; $('.man').style.display = m === 'an' ? '' : 'none';
      draw();
    }
    el.querySelectorAll('[data-m]').forEach(b => b.onclick = () => setMode(b.dataset.m));
    el.querySelectorAll('select').forEach(s => s.addEventListener('change', draw));
    setMode('nn');
    return { redraw() { placeLabels(); }, onSlide() { placeLabels(); }, destroy() {} };
  };
})();
