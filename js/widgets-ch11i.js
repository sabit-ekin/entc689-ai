/* Chapter 11 (Transformers and large language models), ninth widget file: Section 11.9 (decoding).
   c11lib9    the models behind the widgets, also run by tools/figures/fig119.py (with node) to check its numbers:
              red     five logits for "I like red ___", softmax with a temperature, entropy;
              tree    a three-step toy tree of next-word probabilities for greedy and beam search;
              lm      a word-bigram model counted from a short text written for this section, with add-lambda
                      smoothing so that every word has a small probability after every other word;
              filters top-k, top-p (nucleus) and min-p; a frequency penalty; one decoding step and a generator.
   c11loop    an animation of the decoding loop: four rounds after "I like red", each through the model, softmax, pick and end check.
   c11beam    an animation of greedy and beam search (B = 1, 2, 3) on the toy tree.
   c11temp    softmax with a temperature: edit the logits, change T, draw samples.
   c11filter  top-k, top-p and min-p on the bigram model's next-word distribution after "the" and after "on".
   c11write   generate 24 words with the bigram model: greedy or sampling, temperature, top-p, frequency penalty.
   Order inside one decoding step: penalty on the logits, then temperature, then top-k, top-p and min-p.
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

  /* ---------------- softmax, temperature, entropy ---------------- */
  function softmaxT(z, T) {
    const m = Math.max.apply(null, z), e = z.map(v => Math.exp((v - m) / T)), s = e.reduce((a, b) => a + b, 0);
    return e.map(v => v / s);
  }
  const entropyBits = p => -p.reduce((s, v) => s + (v > 0 ? v * Math.log2(v) : 0), 0);
  const RED = { words: ['apples', 'roses', 'wine', 'shoes', 'cars'], z: [2.2, 1.6, 1.0, 0.4, -0.6] };

  /* ---------------- greedy and beam search on a toy tree ---------------- */
  // TREE[prefix] = [[word, probability], ...]; prefixes are the words after the prompt, joined by spaces
  const PROMPT = "I'd like a";
  const TREE = {
    '': [['cup', 0.5], ['slice', 0.4], ['car', 0.1]],
    'cup': [['of', 0.45], ['now', 0.3], ['please', 0.25]],
    'slice': [['of', 0.9], ['please', 0.1]],
    'car': [['today', 0.6], ['please', 0.4]],
    'cup of': [['tea', 0.6], ['coffee', 0.4]],
    'cup now': [['please', 1.0]],
    'cup please': [['.', 1.0]],
    'slice of': [['cake', 0.55], ['pizza', 0.45]],
    'slice please': [['.', 1.0]],
    'car today': [['.', 1.0]],
    'car please': [['.', 1.0]]
  };
  // beam search with width B for `steps` steps; returns the beams kept after every step (and every candidate)
  function beamSearch(B, steps) {
    let beams = [{ w: [], p: 1 }];
    const hist = [];
    for (let s = 0; s < steps; s++) {
      const cand = [];
      beams.forEach(b => (TREE[b.w.join(' ')] || []).forEach(([w, q]) => cand.push({ w: b.w.concat(w), p: b.p * q })));
      cand.sort((a, b) => b.p - a.p);
      beams = cand.slice(0, B);
      hist.push({ cand, kept: beams.map(b => b.w.join(' ')) });
    }
    return { beams, hist };
  }

  /* ---------------- a word-bigram model ---------------- */
  const TEXT = 'the cat sat on the mat . the dog sat on the rug . the cat saw a bird in the garden . the bird sang a song . ' +
    'the dog ran to the park . a girl threw a ball in the park . the dog caught the ball . the cat sat on the fence . ' +
    'the sun was warm on the porch . the cat slept on the porch . a boy read a book in the garden . the girl gave the dog a bone . ' +
    'the bird flew over the house . the house was quiet at night . the dog barked at the cat .';
  const TOK = TEXT.split(' ');
  const V = [];
  TOK.forEach(w => { if (V.indexOf(w) < 0) V.push(w); });
  const IX = {}; V.forEach((w, i) => { IX[w] = i; });
  const C = V.map(() => V.map(() => 0));
  for (let i = 0; i + 1 < TOK.length; i++) C[IX[TOK[i]]][IX[TOK[i + 1]]]++;
  const LAM = 0.011;                                                  // add-lambda smoothing: the long tail
  const lmLogits = prev => C[IX[prev]].map(c => Math.log(c + LAM));
  const lmProbs = (prev, T) => softmaxT(lmLogits(prev), T || 1);

  /* ---------------- filters ---------------- */
  // each returns a 0/1 mask over the vocabulary; ties are broken by vocabulary order
  const order = p => p.map((v, i) => i).sort((a, b) => p[b] - p[a] || a - b);
  function topK(p, k) { const m = p.map(() => 0); order(p).slice(0, k).forEach(i => { m[i] = 1; }); return m; }
  function topP(p, P) {
    const m = p.map(() => 0); let c = 0;
    for (const i of order(p)) { m[i] = 1; c += p[i]; if (c >= P - 1e-12) break; }
    return m;
  }
  function minP(p, f) { const mx = Math.max.apply(null, p); return p.map(v => (v >= f * mx ? 1 : 0)); }
  function renorm(p, m) { const s = p.reduce((a, v, i) => a + v * m[i], 0); return p.map((v, i) => (m[i] ? v / s : 0)); }

  // one decoding step. o: { greedy, T, k, P, minp, alpha } (alpha: frequency penalty per earlier use)
  function decodeStep(prev, hist, o, u) {
    let z = lmLogits(prev);
    if (o.alpha) { const cnt = V.map(() => 0); hist.forEach(w => { cnt[IX[w]]++; }); z = z.map((v, i) => v - o.alpha * cnt[i]); }
    if (o.greedy) {
      let b = 0; z.forEach((v, i) => { if (v > z[b]) b = i; });
      const p = softmaxT(z, 1);
      return { w: V[b], p, mask: p.map((v, i) => (i === b ? 1 : 0)), q: p.map((v, i) => (i === b ? 1 : 0)) };
    }
    const p = softmaxT(z, o.T || 1);
    let mask = p.map(() => 1);
    if (o.k) mask = mask.map((v, i) => v * topK(p, o.k)[i]);
    if (o.P && o.P < 1) { const m2 = topP(p, o.P); mask = mask.map((v, i) => v * m2[i]); }
    if (o.minp) { const m3 = minP(p, o.minp); mask = mask.map((v, i) => v * m3[i]); }
    const q = renorm(p, mask);
    let c = 0, w = V[order(q)[0]];
    for (let i = 0; i < V.length; i++) { c += q[i]; if (u < c) { w = V[i]; break; } }
    return { w, p, mask, q };
  }
  function generate(o, seed, n, start) {
    const u = rng(seed), out = [start || 'the'], steps = [];
    for (let s = 0; s < n; s++) {
      const r = decodeStep(out[out.length - 1], out, o, u());
      steps.push(r); out.push(r.w);
    }
    return { words: out, steps };
  }
  // text statistics: repeated word pairs (a pair seen before in the same text) and pairs the text never contains
  function textStats(words) {
    const seen = {}; let rep = 0, unseen = 0;
    for (let i = 0; i + 1 < words.length; i++) {
      const key = words[i] + ' ' + words[i + 1];
      if (seen[key]) rep++; seen[key] = 1;
      if (!C[IX[words[i]]][IX[words[i + 1]]]) unseen++;
    }
    return { rep, unseen, pairs: words.length - 1 };
  }

  W.c11lib9 = { rng, softmaxT, entropyBits, RED, PROMPT, TREE, beamSearch, TEXT, V, C, LAM, lmLogits, lmProbs, order, topK, topP, minP, renorm, decodeStep, generate, textStats };
  if (typeof document === 'undefined') return;

  const G = () => root.GD;
  const reduced = () => (G() && G().reducedMotion) ? G().reducedMotion() : false;
  const pal = n => `--pc:var(--p-${n});--ps:var(--p-${n}-soft)`;
  const visible = el => el.isConnected && el.getClientRects().length > 0;
  const f3 = v => v.toFixed(3).replace(/^0\./, '.');
  function whenSeen(el, cb) {
    if (!('IntersectionObserver' in root)) { cb(); return { disconnect() {} }; }
    const io = new IntersectionObserver(es => { if (es.some(e => e.isIntersecting)) { io.disconnect(); cb(); } }, { threshold: 0.35 });
    io.observe(el); return io;
  }
  const TS = [0.3, 0.5, 0.7, 1, 1.3, 1.6, 2];                          // temperature stops shared by the widgets

  if (!document.getElementById('c11i-style')) {
    const st = document.createElement('style'); st.id = 'c11i-style';
    st.textContent = `
.c11-i.bench-b { grid-template-columns: minmax(0, 1.9fr) minmax(0, 1fr); align-items: start; }
.c11-i svg { width: 100%; height: auto; display: block; max-height: 19em; }
.c11-i .panel { display: grid; gap: .55em; }
.c11-i .metrics { margin: 0; }
.c11-i .metrics b { display: block; white-space: nowrap; overflow: hidden; }
.c11-i .say { font: 400 .82em/1.45 var(--ui); background: var(--sunk); border-radius: 8px; padding: .45em .7em; overflow: hidden; height: 4.6em; }
.c11-i .say b { color: var(--ink); }
.c11-i text { font: 600 12px var(--ui); fill: var(--ink-2); }
.c11-i text.ink { fill: var(--ink); }
.c11-i text.sm { font-size: 11px; font-weight: 500; }
.c11-i text.big { font-size: 13.5px; font-weight: 700; fill: var(--ink); }
.c11-i .pf { fill: var(--ps); stroke: var(--pc); stroke-width: 1.4; }
.c11-i .ps { stroke: var(--pc); fill: none; }
.c11-i .pd { fill: var(--pc); }
.c11-i .pt { fill: var(--pc); }
.c11-i select { font: inherit; font-size: .9em; padding: .2em .4em; border-radius: 6px; border: 1px solid var(--line); background: var(--surface); color: var(--ink); }
.c11-i .row { display: flex; gap: .5em; align-items: center; flex-wrap: wrap; }
.c11-i [data-a=go] { min-width: 6.6em; }
.c11-lp.bench-b { grid-template-columns: minmax(0, 1fr); }
.c11-lp .panel { grid-template-columns: auto minmax(0, 1fr); align-items: center; }
.c11-lp .say { height: 3.2em; }
@media (max-width: 640px) { .c11-lp .panel { grid-template-columns: minmax(0, 1fr); } .c11-lp .say { height: 5.9em; } }
.c11-wr .txt { font: 500 .95em/1.7 var(--mono, monospace); background: var(--sunk); border-radius: 8px; padding: .5em .75em; height: 7.2em; overflow: hidden; color: var(--ink); }
.c11-wr .txt span { border-radius: 3px; padding: 0 .1em; }
.c11-wr .txt .rep { background: var(--p-gold-soft); box-shadow: inset 0 -2px 0 var(--p-gold); }
.c11-wr .txt .uns { background: var(--p-rose-soft); box-shadow: inset 0 -2px 0 var(--p-rose); }
.c11-wr .txt .cur { outline: 2px solid var(--p-blue); }
.c11-wr .key { font: 500 .78em/1.4 var(--ui); color: var(--ink-2); display: flex; gap: 1em; flex-wrap: wrap; margin: .35em 0 0; }
.c11-wr .key i { font-style: normal; padding: 0 .35em; border-radius: 3px; }
@container (max-width: 860px) { .c11-i.bench-b { grid-template-columns: minmax(0, 1fr); } }
@media (max-width: 640px) { .c11-i .say { height: 7.2em; } .c11-wr .txt { height: 11.5em; } }
`;
    document.head.appendChild(st);
  }
  const L9 = W.c11lib9;
  const ctlT = (n, id, label, max, val) => `<div class="ctl"><div class="r"><label for="${id}${n}">${label}</label><output id="${id}o${n}"></output></div><input type="range" id="${id}${n}" min="0" max="${max}" step="1" value="${val}"></div>`;

  /* ====================================================================
     c11loop: the decoding loop, one round per token (animation)
     ==================================================================== */
  // four rounds after "I like red": five candidate words with their logits each; greedy takes the first (the largest)
  const LOOP = [
    { words: ['apples', 'roses', 'wine', 'shoes', 'cars'], z: [2.2, 1.6, 1.0, 0.4, -0.6] },
    { words: ['and', '.', 'too', 'pie', '⟨end⟩'], z: [1.9, 1.5, 0.8, 0.2, 0.5] },
    { words: ['roses', 'wine', 'pears', 'cars', '⟨end⟩'], z: [2.0, 1.4, 1.1, 0.1, -1.0] },
    { words: ['⟨end⟩', '.', 'too', 'and', 'wine'], z: [2.4, 1.6, 0.6, 0.3, -0.5] }
  ];
  W.c11loop = function (el) {
    const n = ++uid, R = LOOP.length, DT = 3.4, END = '⟨end⟩';
    LOOP.forEach(r => { r.p = softmaxT(r.z, 1); });
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'The decoding loop')}</b><span class="mini">a decoder-only transformer writes after "I like red", one token per round; the pick here is greedy (the likeliest word)</span></div>
      <div class="bench-b c11-i c11-lp">
        <div><svg viewBox="0 0 720 248" role="img" aria-labelledby="c11lp-d${n}"><desc id="c11lp-d${n}">The text so far goes through the embedding lookup, the decoder layers and a linear layer, which gives one logit per word; the softmax turns the logits into probabilities; the likeliest word is picked and checked: if it is not the end token, it is appended to the text and the loop runs again. Four rounds write apples, and, roses, then the end token stops the loop.</desc></svg></div>
        <div class="panel">
          <div class="btns"><button class="btn primary" type="button" data-a="replay">Replay</button><button class="btn" type="button" data-a="step">Next round</button></div>
          <div class="say" aria-live="polite"></div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s), svg = $('svg'), say = $('.say');
    let t = R * DT, raf = 0, t0 = 0, seen = null;
    const BOX = [[8, 'slate', 'Embedding', 'lookup', 104], [128, 'blue', 'Decoder', 'layers × N', 110], [254, 'purple', 'Linear', 'layer', 82]];
    const ease = x => (x <= 0 ? 0 : x >= 1 ? 1 : x * x * (3 - 2 * x));
    const seg = (f, a, b) => ease((f - a) / (b - a));
    function chipW(w) { return 7.4 * w.length + 14; }
    function paint() {
      const tt = Math.max(0, t), done = tt >= R * DT, r = Math.min(R - 1, Math.floor(tt / DT)), f = done ? 1 : tt / DT - r;
      const cur = LOOP[r], pick = cur.words[0], isEnd = pick === END;
      const P = [];
      // the text so far: prompt chips, then the words appended in earlier rounds (and this round's, once it has looped back)
      const words = ['I', 'like', 'red'];
      for (let k = 0; k < r; k++) words.push(LOOP[k].words[0]);
      if (f >= 0.985 && !isEnd) words.push(pick);
      let x = 44;
      words.forEach((w, i) => {
        const cw = chipW(w), c = i < 3 ? 'slate' : 'gold';
        P.push(`<g style="${pal(c)}"><rect class="pf" x="${x}" y="12" width="${cw}" height="24" rx="6"/><text class="ink" x="${x + cw / 2}" y="28.5" text-anchor="middle">${esc(w)}</text></g>`);
        x += cw + 6;
      });
      if (done) P.push(`<g style="${pal('rose')}"><rect class="ps" x="${x}" y="12" width="${chipW(END) + 10}" height="24" rx="6" style="stroke-width:1.6;stroke-dasharray:4 3"/><text class="pt" x="${x + (chipW(END) + 10) / 2}" y="28.5" text-anchor="middle">${END} stop</text></g>`);
      // pipeline boxes; the active one is drawn thicker while the pulse passes through it
      const pulse = f >= 0.08 && f < 0.42 ? 8 + (340 - 8) * seg(f, 0.08, 0.42) : -1;
      P.push(`<g style="${pal('slate')}"><path class="ps" d="M60,37 L60,70" style="stroke-width:1.8"/><path class="pd" d="M60,72 L56.5,64 L63.5,64 Z"/></g>`);
      BOX.forEach(([bx, c, a, b, bw]) => {
        const on = pulse >= bx && pulse <= bx + bw;
        P.push(`<g style="${pal(c)}"><rect class="pf" x="${bx}" y="74" width="${bw}" height="48" rx="8" style="stroke-width:${on ? 3 : 1.4}"/><text class="pt" x="${bx + bw / 2}" y="95" text-anchor="middle" style="font-weight:700;font-size:13px">${a}</text><text class="sm" x="${bx + bw / 2}" y="111" text-anchor="middle">${b}</text></g>`);
      });
      [[112, 126], [238, 252], [336, 352], [488, 502], [634, 648]].forEach(([a, b]) => P.push(`<g style="${pal('slate')}"><line class="ps" x1="${a}" y1="98" x2="${b - 2}" y2="98" style="stroke-width:1.8"/><path class="pd" d="M${b},98 L${b - 7},94.5 L${b - 7},101.5 Z"/></g>`));
      if (pulse >= 0) P.push(`<g style="${pal('gold')}"><circle class="pd" cx="${pulse}" cy="98" r="6"/></g>`);
      // logits (purple, from a zero line) and probabilities (teal, from a base line)
      const gl = seg(f, 0.42, 0.58), gp = seg(f, 0.58, 0.74), picked = f >= 0.76;
      P.push(`<text class="sm" x="421" y="66" text-anchor="middle">logits z</text><text class="sm" x="567" y="66" text-anchor="middle">softmax: probabilities</text><text class="sm" x="681" y="66" text-anchor="middle">greedy pick</text>`);
      P.push(`<line x1="354" y1="104" x2="488" y2="104" style="stroke:var(--line);stroke-width:1"/><line x1="502" y1="124" x2="634" y2="124" style="stroke:var(--line);stroke-width:1"/>`);
      cur.z.forEach((z, j) => {
        const bx = 358 + j * 26, hgt = 13 * z * gl;
        P.push(`<g style="${pal('purple')}"><rect class="pd" x="${bx}" y="${(hgt >= 0 ? 104 - hgt : 104).toFixed(1)}" width="20" height="${Math.abs(hgt).toFixed(1)}" rx="1.5"/></g>`);
        const px = 506 + j * 26, ph = 62 * cur.p[j] * gp, best = picked && j === 0;
        P.push(`<g style="${pal(best ? 'gold' : 'teal')}"><rect class="pd" x="${px}" y="${(124 - ph).toFixed(1)}" width="20" height="${ph.toFixed(1)}" rx="1.5"/>` +
          (gp > 0.98 ? `<text class="pt" x="${px + 10}" y="${(120 - ph).toFixed(1)}" text-anchor="middle" style="font-size:9.5px;font-weight:700">${f3(cur.p[j])}</text>` : '') + '</g>');
        if (gl > 0) P.push(`<text class="${best ? 'ink' : 'sm'}" x="${px + 14}" y="135" text-anchor="end" transform="rotate(-40 ${px + 14} 135)" style="font-size:10px">${esc(cur.words[j])}</text>`);
      });
      // the pick, the end check and the way back
      P.push(`<g style="${pal('gold')}"><rect class="pf" x="648" y="80" width="66" height="36" rx="7" style="stroke-width:${picked ? 2.6 : 1.2};opacity:${picked ? 1 : 0.45}"/>` +
        (picked ? `<text class="ink" x="681" y="102.5" text-anchor="middle" style="font-weight:700">${esc(pick)}</text>` : '') + '</g>');
      const chk = f >= 0.84;
      P.push(`<g style="${pal(chk ? (isEnd ? 'rose' : 'green') : 'slate')}"><line class="ps" x1="681" y1="117" x2="681" y2="144" style="stroke-width:1.8"/><path class="pf" d="M681,148 L705,167 L681,186 L657,167 Z" style="stroke-width:${chk ? 2.4 : 1.2}"/><text class="pt" x="681" y="171" text-anchor="middle" style="font-size:10px">end?</text></g>`);
      P.push(`<g style="${pal(chk && isEnd ? 'rose' : 'slate')};opacity:${chk && isEnd ? 1 : 0.5}"><text class="pt" x="651" y="207" text-anchor="end" style="font-weight:700">yes: stop</text></g>`);
      const back = chk && !isEnd;
      P.push(`<g style="${pal(back ? 'green' : 'slate')};opacity:${back ? 1 : 0.5}"><path class="ps" d="M681,187 L681,228 L24,228 L24,24 L36,24" style="stroke-width:${back ? 2.2 : 1.4}"/><path class="pd" d="M42,24 L34,20.5 L34,27.5 Z"/>` +
        `<text class="pt" x="360" y="244" text-anchor="middle" style="font-weight:700">no: append the word to the text and run the model again</text></g>`);
      if (back && f < 0.985) {
        // the picked word rides back along the path to the text
        const pts = [[681, 187], [681, 228], [24, 228], [24, 24]], len = [41, 657, 204], tot = 902;
        let d = tot * seg(f, 0.86, 0.985), k = 0;
        while (k < 2 && d > len[k]) { d -= len[k]; k++; }
        const a = pts[k], b = pts[k + 1], u = Math.min(1, d / len[k]);
        P.push(`<g style="${pal('gold')}"><circle class="pd" cx="${(a[0] + (b[0] - a[0]) * u).toFixed(1)}" cy="${(a[1] + (b[1] - a[1]) * u).toFixed(1)}" r="6"/></g>`);
      }
      svg.innerHTML = `<desc id="c11lp-d${n}">${esc(svg.querySelector('desc') ? svg.querySelector('desc').textContent : '')}</desc>` + P.join('');
      const text = words.slice(0, words.length).join(' ');
      say.innerHTML = done ? `<b>Done.</b> Four forward passes wrote "apples and roses" and then the end token. Every round runs the whole model once and adds one token; Replay to watch again.`
        : f < 0.42 ? `<b>Round ${r + 1}:</b> the text "${esc(text)}" goes through the embedding lookup, every decoder layer and the linear layer.`
        : f < 0.58 ? `<b>Round ${r + 1}:</b> the linear layer gives one logit per vocabulary word (five shown); larger means more likely.`
        : f < 0.76 ? `<b>Round ${r + 1}:</b> the softmax turns the logits into probabilities that sum to 1.`
        : f < 0.84 ? `<b>Round ${r + 1}:</b> greedy decoding picks the likeliest word, "${esc(pick)}" with ${f3(cur.p[0])}. Sampling would draw one at random instead.`
        : isEnd ? `<b>Round ${r + 1}:</b> the pick is the end token, so the loop stops.`
          : `<b>Round ${r + 1}:</b> "${esc(pick)}" is not the end token: it is appended, and the model runs again on the longer text.`;
    }
    function stop() { if (raf) { cancelAnimationFrame(raf); raf = 0; } }
    function frame(now) {
      if (!visible(svg)) { stop(); t = R * DT; paint(); rearm(); return; }   // left mid-way: show the end, play again when seen
      t = Math.max(0, (now - t0) / 1000); if (t >= R * DT) { stop(); t = R * DT; }
      paint(); if (raf) raf = requestAnimationFrame(frame);
    }
    function rearm() { seen && seen.disconnect(); seen = whenSeen(el, () => { if (!reduced()) play(0); }); }
    function play(from) { stop(); if (reduced()) { t = R * DT; paint(); return; } t = from || 0; t0 = performance.now() - t * 1000; paint(); raf = requestAnimationFrame(frame); }
    $('[data-a=replay]').addEventListener('click', () => play(0));
    $('[data-a=step]').addEventListener('click', () => {
      // jump to the end of the current round (or start the next one)
      stop();
      const r = Math.floor(t / DT + 0.002);
      t = t >= R * DT ? DT * 0.999 : Math.min(R * DT, (r + 1) * DT - 0.001 * DT);
      if (t >= R * DT - 0.01 * DT) t = R * DT;
      paint();
    });
    paint();
    seen = whenSeen(el, () => { if (!reduced()) play(0); });
    return { redraw() { if (!raf) paint(); }, onSlide() { if (!raf) paint(); }, destroy() { stop(); seen && seen.disconnect(); } };
  };

  /* ====================================================================
     c11beam: greedy and beam search on a toy tree (animation)
     ==================================================================== */
  W.c11beam = function (el) {
    const n = ++uid, TREE = L9.TREE, STEPS = 3, DT = 1.5;
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Greedy and beam search')}</b><span class="mini">next-word probabilities of a toy model; a node's score is the probability of the whole sequence so far</span></div>
      <div class="bench-b c11-i c11-bm">
        <div><svg viewBox="0 0 640 286" role="img" aria-labelledby="c11bm-d${n}"><desc id="c11bm-d${n}">A tree of continuations of "I'd like a". Step by step, the search scores the candidates, keeps the best B and prunes the rest; branches it never expands stay faint.</desc></svg></div>
        <div class="panel">
          <div class="btns" role="group" aria-label="Beam width"><button class="btn primary" type="button" data-b="1" aria-pressed="true">Greedy (B = 1)</button><button class="btn" type="button" data-b="2" aria-pressed="false">Beam B = 2</button><button class="btn" type="button" data-b="3" aria-pressed="false">B = 3</button></div>
          <div class="btns"><button class="btn" type="button" data-a="replay">Replay</button><button class="btn" type="button" data-a="step">Step</button></div>
          <div class="metrics"><div><span>step</span><b class="m-s">0</b></div><div><span>sequences scored</span><b class="m-c">0</b></div><div><span>best so far</span><b class="m-p">–</b></div></div>
        </div>
      </div>
      <div class="c11-i" style="margin-top:.5em"><div class="say" aria-live="polite"></div></div>`;
    const $ = s => el.querySelector(s), svg = $('svg'), say = el.querySelector('.say');
    // layout: leaves in order, parents centered on their children
    const LX = [8, 168, 328, 488], NW = 108, NH = 24;
    const pos = {}, leaves = [];
    (function walk(pref, d) {
      const ch = TREE[pref] || [];
      if (!ch.length || d === STEPS) { leaves.push(pref); return; }
      ch.forEach(([w]) => walk(pref ? pref + ' ' + w : w, d + 1));
    })('', 0);
    leaves.forEach((k, i) => { pos[k] = 22 + i * 29; });
    (function setY(pref, d) {
      if (pos[pref] !== undefined) return pos[pref];
      const ch = (TREE[pref] || []).map(([w]) => setY(pref ? pref + ' ' + w : w, d + 1));
      pos[pref] = ch.reduce((a, b) => a + b, 0) / ch.length; return pos[pref];
    })('', 0);
    const prob = {}; (function pr(pref, p) { prob[pref] = p; (TREE[pref] || []).forEach(([w, q]) => pr(pref ? pref + ' ' + w : w, p * q)); })('', 1);
    const depth = k => (k ? k.split(' ').length : 0);
    let B = 1, t = STEPS * DT + 1, raf = 0, t0 = 0, seen = null, run;
    function paint() {
      const s = Math.min(STEPS, Math.floor(t / DT)), frac = t / DT - s, done = t >= STEPS * DT;
      // step k (1-based) shows its candidates during [k-1, k) and prunes at k - 1 + 0.55
      const shown = {}, kept = { '': 1 }, pruned = {};
      let scored = 0;
      for (let k = 1; k <= STEPS; k++) {
        if (t < (k - 1) * DT) break;
        const h = run.hist[k - 1];
        h.cand.forEach(c => { shown[c.w.join(' ')] = k; });
        scored += h.cand.length;
        if (t >= (k - 1 + 0.55) * DT) h.cand.forEach(c => { const key = c.w.join(' '); if (h.kept.indexOf(key) >= 0) kept[key] = 1; else pruned[key] = 1; });
      }
      const p = [];
      p.push(`<text class="big" x="${LX[0] + 4}" y="${pos[''] + 5}">${esc(L9.PROMPT)}</text>`);
      Object.keys(pos).forEach(k => {
        if (!k) return;
        const d = depth(k), par = k.split(' ').slice(0, -1).join(' '), x = LX[d], y = pos[k], px = d === 1 ? LX[0] + 78 : LX[d - 1] + NW;
        const w = k.split(' ').pop(), q = (TREE[par] || []).find(e => e[0] === w)[1];
        const on = shown[k] !== undefined, kp = kept[k], pr = pruned[k];
        const best = done && run.beams[0].w.join(' ').indexOf(k) === 0 && (run.beams[0].w.join(' ') === k || run.beams[0].w.join(' ').startsWith(k + ' '));
        const c = best ? 'gold' : kp ? 'blue' : pr ? 'slate' : 'slate';
        const op = on ? (pr ? 0.45 : 1) : 0.18;
        p.push(`<g style="${pal(c)};opacity:${op}"><path class="ps" d="M${px},${pos[par]} C${px + 22},${pos[par]} ${x - 22},${y} ${x},${y}" style="stroke-width:${kp || best ? 2.4 : 1.3}${on ? '' : ';stroke-dasharray:3 3'}"/>` +
          `<text class="sm" x="${(px + x) / 2}" y="${(pos[par] + y) / 2 - 3}" text-anchor="middle">${f3(q)}</text>` +
          `<rect class="${kp || best ? 'pf' : 'ps'}" x="${x}" y="${y - NH / 2}" width="${NW}" height="${NH}" rx="6" style="stroke-width:${best ? 2.4 : 1.3}${on ? '' : ';stroke-dasharray:3 3'}"/>` +
          `<text class="ink" x="${x + 8}" y="${y + 4}">${esc(w)}</text>` +
          (on ? `<text class="pt" x="${x + NW - 7}" y="${y + 4}" text-anchor="end" style="font-weight:700">${f3(prob[k])}</text>` : '') +
          (pr ? `<line x1="${x + 4}" x2="${x + NW - 4}" y1="${y}" y2="${y}" style="stroke:var(--ink-2);stroke-width:1.2"/>` : '') + '</g>');
      });
      svg.innerHTML = `<desc id="c11bm-d${n}">${esc(svg.querySelector('desc') ? svg.querySelector('desc').textContent : '')}</desc>` + p.join('');
      const kk = Object.keys(kept).filter(k => k && depth(k) === Math.max.apply(null, Object.keys(kept).map(depth)));
      const bestK = kk.sort((a, b) => prob[b] - prob[a])[0];
      $('.m-s').textContent = Math.min(STEPS, s + (frac > 0 && !done ? 1 : 0)) + ' of ' + STEPS;
      $('.m-c').textContent = scored;
      $('.m-p').textContent = bestK ? f3(prob[bestK]) : '–';
      const g1 = L9.beamSearch(1, STEPS).beams[0];
      say.innerHTML = done
        ? (B === 1 ? `<b>Greedy</b> took the best word each time and ended with "${esc(g1.w.join(' '))}", probability ${f3(g1.p)}. Try B = 2.`
          : `<b>Beam B = ${B}</b> found "${esc(run.beams[0].w.join(' '))}", probability ${f3(run.beams[0].p)}, better than greedy's ${f3(g1.p)}: "slice" (.4) lost to "cup" (.5) at step 1 but leads to "of" (.9).`)
        : t < 0.01 ? 'Press Replay or Step.'
          : `<b>Step ${Math.min(STEPS, s + 1)}:</b> score every one-word continuation of the ${B === 1 ? 'one sequence kept' : `${B} sequences kept`}, multiply the probabilities, keep the best ${B}.`;
    }
    function stop() { if (raf) { cancelAnimationFrame(raf); raf = 0; } }
    function frame(now) {
      if (!visible(svg)) { stop(); t = STEPS * DT + 1; paint(); seen && seen.disconnect(); seen = whenSeen(el, () => { if (!reduced()) play(); }); return; }
      t = (now - t0) / 1000; if (t >= STEPS * DT + 0.2) { stop(); t = STEPS * DT + 1; }
      paint(); if (raf) raf = requestAnimationFrame(frame);
    }
    function play() { stop(); if (reduced()) { t = STEPS * DT + 1; paint(); return; } t = 0; t0 = performance.now(); paint(); raf = requestAnimationFrame(frame); }
    function setB(b) {
      B = b; run = L9.beamSearch(B, STEPS);
      el.querySelectorAll('[data-b]').forEach(x => { const on = +x.dataset.b === b; x.classList.toggle('primary', on); x.setAttribute('aria-pressed', String(on)); });
      play();
    }
    el.querySelectorAll('[data-b]').forEach(x => x.addEventListener('click', () => setB(+x.dataset.b)));
    $('[data-a=replay]').addEventListener('click', play);
    $('[data-a=step]').addEventListener('click', () => { stop(); const s = t >= STEPS * DT ? 0 : Math.floor(t / DT + 1e-9) + 1; t = Math.min(STEPS * DT + 1, s * DT + 0.6 * DT); if (s >= STEPS) t = STEPS * DT + 1; paint(); });
    run = L9.beamSearch(B, STEPS); paint();
    seen = whenSeen(el, () => { if (!reduced()) play(); });
    return { redraw() { if (!raf) paint(); }, onSlide() { if (!raf) paint(); }, destroy() { stop(); seen && seen.disconnect(); } };
  };

  /* ====================================================================
     c11temp: softmax with a temperature, and samples
     ==================================================================== */
  W.c11temp = function (el) {
    const n = ++uid, R = L9.RED, NS = 200;
    const TT = [0.1, 0.2, 0.3, 0.5, 0.7, 1, 1.5, 2, 3, 5, 10];
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Softmax with a temperature')}</b><span class="mini">"I like red ___": five logits, the probabilities softmax(z / T), and ${NS} samples drawn from them</span></div>
      <div class="bench-b c11-i c11-tp">
        <div><svg viewBox="0 0 520 262" role="img" aria-labelledby="c11tp-d${n}"><desc id="c11tp-d${n}">Bars of the probability of each of five words at the chosen temperature, with the share of samples that picked each word beside it, and the logits below.</desc></svg></div>
        <div class="panel">
          ${ctlT(n, 'c11tp-t', 'temperature T', TT.length - 1, 5)}
          <div class="row"><label for="c11tp-w${n}">edit logit</label><select id="c11tp-w${n}">${R.words.map((w, i) => `<option value="${i}">${w}</option>`).join('')}</select></div>
          ${ctlT(n, 'c11tp-z', 'logit z', 70, 0)}
          <div class="btns"><button class="btn primary" type="button" data-a="go">Sample ${NS}</button><button class="btn" type="button" data-a="reset">Reset</button></div>
          <div class="metrics"><div><span>top probability</span><b class="m-t">–</b></div><div><span>entropy (bits)</span><b class="m-h">–</b></div><div><span>samples</span><b class="m-n">0</b></div></div>
        </div>
      </div>
      <div class="c11-i" style="margin-top:.5em"><div class="say" aria-live="polite"></div></div>`;
    const $ = s => el.querySelector(s), svg = $('svg'), say = el.querySelector('.say');
    const tS = $(`#c11tp-t${n}`), wS = $(`#c11tp-w${n}`), zS = $(`#c11tp-z${n}`);
    let z = R.z.slice(), cnt = null, seed = 7;
    const zv = () => (+zS.value - 30) / 10;                              // -3 .. 4 in steps of 0.1
    const COL = ['rose', 'purple', 'orange', 'blue', 'teal'];
    function draw() {
      const T = TT[+tS.value], p = L9.softmaxT(z, T), H = L9.entropyBits(p), tot = cnt ? cnt.reduce((a, b) => a + b, 0) : 0;
      $(`#c11tp-to${n}`).textContent = T; $(`#c11tp-zo${n}`).textContent = z[+wS.value].toFixed(1);
      const Y = v => 214 - 180 * v, o = [];
      for (let v = 0; v <= 1.001; v += 0.25) o.push(`<line x1="40" x2="512" y1="${Y(v)}" y2="${Y(v)}" style="stroke:var(--line)"/><text class="sm" x="34" y="${Y(v) + 4}" text-anchor="end">${v.toFixed(2).replace(/0$/, '')}</text>`);
      R.words.forEach((w, i) => {
        const x = 62 + 92 * i;
        o.push(`<g style="${pal(COL[i])}"><rect class="pd" x="${x}" y="${Y(p[i]).toFixed(1)}" width="36" height="${(214 - Y(p[i])).toFixed(1)}" rx="2"/>` +
          `<text class="pt" x="${x + 18}" y="${(Y(p[i]) - 5).toFixed(1)}" text-anchor="middle" style="font-weight:700">${f3(p[i])}</text>` +
          (cnt ? `<rect class="pf" x="${x + 40}" y="${Y(cnt[i] / tot).toFixed(1)}" width="18" height="${(214 - Y(cnt[i] / tot)).toFixed(1)}" rx="2" style="stroke-dasharray:3 2"/>` : '') + '</g>' +
          `<text class="ink" x="${x + 26}" y="232" text-anchor="middle">${w}</text><text class="sm" x="${x + 26}" y="250" text-anchor="middle">z = ${z[i].toFixed(1)}</text>`);
      });
      o.push(`<text class="sm" x="40" y="18">probability (solid)${cnt ? ', share of the samples (dashed)' : ''}</text>`);
      svg.innerHTML = o.join('');
      $('.m-t').textContent = f3(Math.max.apply(null, p)); $('.m-h').textContent = H.toFixed(2); $('.m-n').textContent = tot;
      say.innerHTML = T <= 0.2 ? `<b>T = ${T}:</b> almost all the probability on the top word: close to greedy decoding (entropy ${H.toFixed(2)} bits).`
        : T >= 5 ? `<b>T = ${T}:</b> nearly uniform; the maximum entropy for five words is log₂ 5 = 2.32 bits. Unlikely words get picked often.`
          : `<b>T = ${T}:</b> the logits are divided by T before the softmax. ${T < 1 ? 'T < 1 sharpens the distribution.' : T > 1 ? 'T > 1 flattens it.' : 'T = 1 leaves it as the model gave it.'} The order of the words never changes.`;
    }
    function sample() {
      const u = rng(seed++), p = L9.softmaxT(z, TT[+tS.value]); cnt = p.map(() => 0);
      for (let s = 0; s < NS; s++) { let c = 0; const r = u(); let k = p.length - 1; for (let i = 0; i < p.length; i++) { c += p[i]; if (r < c) { k = i; break; } } cnt[k]++; }
      draw();
    }
    const syncZ = () => { zS.value = Math.round(z[+wS.value] * 10) + 30; };
    tS.addEventListener('input', () => { cnt = null; draw(); });
    wS.addEventListener('change', () => { syncZ(); draw(); });
    zS.addEventListener('input', () => { z[+wS.value] = zv(); cnt = null; draw(); });
    $('[data-a=go]').addEventListener('click', sample);
    $('[data-a=reset]').addEventListener('click', () => { z = R.z.slice(); tS.value = 5; cnt = null; syncZ(); draw(); });
    syncZ(); draw();
    return { redraw: draw, onSlide: draw };
  };

  /* ====================================================================
     c11filter: top-k, top-p and min-p on two contexts of the bigram model
     ==================================================================== */
  W.c11filter = function (el) {
    const n = ++uid, SHOW = 12, KS = [1, 2, 3, 5, 8, 12, 0], PS = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1], MS = [0, 0.02, 0.05, 0.1, 0.2, 0.3];
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Top-k, top-p and min-p')}</b><span class="mini">the next-word distribution of the section's bigram model after "the" (flat) or after "on" (peaked); the twelve likeliest of 40 words</span></div>
      <div class="bench-b c11-i c11-fi">
        <div><svg viewBox="0 0 560 270" role="img" aria-labelledby="c11fi-d${n}"><desc id="c11fi-d${n}">Bars of the twelve likeliest next words. Words the filters keep are colored and words they drop are grey; outlined bars show the kept probabilities after renormalizing. A rising line shows the cumulative probability.</desc></svg></div>
        <div class="panel">
          <div class="btns" role="group" aria-label="Context"><button class="btn primary" type="button" data-c="the" aria-pressed="true">after "the"</button><button class="btn" type="button" data-c="on" aria-pressed="false">after "on"</button></div>
          ${ctlT(n, 'c11fi-t', 'temperature T', TS.length - 1, 3)}
          ${ctlT(n, 'c11fi-k', 'top-k', KS.length - 1, KS.length - 1)}
          ${ctlT(n, 'c11fi-p', 'top-p', PS.length - 1, 4)}
          ${ctlT(n, 'c11fi-m', 'min-p', MS.length - 1, 0)}
          <div class="metrics"><div><span>words kept</span><b class="m-k">–</b></div><div><span>mass kept</span><b class="m-m">–</b></div><div><span>top word after</span><b class="m-t">–</b></div></div>
        </div>
      </div>
      <div class="c11-i" style="margin-top:.5em"><div class="say" aria-live="polite"></div></div>`;
    const $ = s => el.querySelector(s), svg = $('svg'), say = el.querySelector('.say');
    const S = {}; ['t', 'k', 'p', 'm'].forEach(k => { S[k] = $(`#c11fi-${k}${n}`); });
    let ctx = 'the';
    function draw() {
      const T = TS[+S.t.value], k = KS[+S.k.value], P = PS[+S.p.value], mp = MS[+S.m.value];
      $(`#c11fi-to${n}`).textContent = T; $(`#c11fi-ko${n}`).textContent = k ? k : 'off'; $(`#c11fi-po${n}`).textContent = P < 1 ? P : 'off'; $(`#c11fi-mo${n}`).textContent = mp ? mp : 'off';
      const r = L9.decodeStep(ctx, [], { T, k, P, minp: mp }, 0), p = r.p, m = r.mask, q = r.q, ord = L9.order(p);
      const kept = m.reduce((a, b) => a + b, 0), mass = p.reduce((a, v, i) => a + v * m[i], 0);
      const top = ord.slice(0, SHOW), rest = ord.slice(SHOW), restP = rest.reduce((a, i) => a + p[i], 0), restK = rest.filter(i => m[i]).length;
      const Y = v => 220 - 190 * v, bw = 34, X = j => 44 + 39 * j, o = [];
      for (let v = 0; v <= 1.001; v += 0.25) o.push(`<line x1="40" x2="556" y1="${Y(v)}" y2="${Y(v)}" style="stroke:var(--line)"/><text class="sm" x="34" y="${Y(v) + 4}" text-anchor="end">${v.toFixed(2).replace(/0$/, '')}</text>`);
      let c = 0; const cum = [];
      top.forEach((i, j) => {
        const x = X(j), on = m[i];
        c += p[i]; cum.push([x + bw / 2, Y(c)]);
        o.push(`<g style="${pal(on ? 'blue' : 'slate')};opacity:${on ? 1 : 0.4}"><rect class="pd" x="${x}" y="${Y(p[i]).toFixed(1)}" width="${bw}" height="${(220 - Y(p[i])).toFixed(1)}" rx="2"/></g>`);
        if (on) o.push(`<g style="${pal('blue')}"><rect class="ps" x="${x}" y="${Y(q[i]).toFixed(1)}" width="${bw}" height="${(220 - Y(q[i])).toFixed(1)}" rx="2" style="stroke-width:1.6;stroke-dasharray:4 2"/></g>`);
        o.push(`<text class="${on ? 'ink' : 'sm'}" x="${x + bw / 2}" y="${236}" text-anchor="middle" transform="rotate(-35 ${x + bw / 2} 236)" style="text-anchor:end">${esc(L9.V[i])}</text>`);
      });
      const xr = X(SHOW);
      o.push(`<g style="${pal(restK ? 'blue' : 'slate')};opacity:${restK ? 1 : 0.4}"><rect class="pd" x="${xr}" y="${Y(restP).toFixed(1)}" width="${bw}" height="${(220 - Y(restP)).toFixed(1)}" rx="2"/></g><text class="sm" x="${xr + bw / 2}" y="236" text-anchor="end" transform="rotate(-35 ${xr + bw / 2} 236)">${rest.length} others</text>`);
      if (P < 1) {
        o.push(`<g style="${pal('orange')}"><path class="ps" d="${cum.map((pt, j) => `${j ? 'L' : 'M'}${pt[0].toFixed(1)},${pt[1].toFixed(1)}`).join('')}" style="stroke-width:2"/>${cum.map(pt => `<circle class="pd" cx="${pt[0].toFixed(1)}" cy="${pt[1].toFixed(1)}" r="2.6"/>`).join('')}` +
          `<line class="ps" x1="40" x2="556" y1="${Y(P)}" y2="${Y(P)}" style="stroke-dasharray:6 4;stroke-width:1.4"/><text class="pt" x="552" y="${Y(P) - 5}" text-anchor="end">top-p = ${P}</text></g>`);
      }
      if (mp) o.push(`<g style="${pal('purple')}"><line class="ps" x1="40" x2="556" y1="${Y(mp * p[ord[0]])}" y2="${Y(mp * p[ord[0]])}" style="stroke-dasharray:3 3;stroke-width:1.4"/><text class="pt" x="552" y="${Y(mp * p[ord[0]]) - 5}" text-anchor="end">min-p × p_max = ${f3(mp * p[ord[0]])}</text></g>`);
      o.push(`<text class="sm" x="44" y="16">probability at T = ${T} (solid); kept words renormalized (dashed outline)</text>`);
      svg.innerHTML = o.join('');
      $('.m-k').textContent = kept + ' of ' + p.length; $('.m-m').textContent = f3(mass); $('.m-t').textContent = f3(Math.max.apply(null, q));
      say.innerHTML = `<b>After "${ctx}":</b> the likeliest word has ${f3(p[ord[0]])}. The filters keep ${kept} word${kept > 1 ? 's' : ''} holding ${(100 * mass).toFixed(1)} % of the probability; sampling uses only those, rescaled to sum to 1.` +
        (ctx === 'the' && k && k < 5 ? ' A small k cuts good words here.' : ctx === 'on' && k && k > 3 ? ' A large k lets nonsense in here.' : '');
    }
    el.querySelectorAll('[data-c]').forEach(b => b.addEventListener('click', () => {
      ctx = b.dataset.c; el.querySelectorAll('[data-c]').forEach(x => { const on = x === b; x.classList.toggle('primary', on); x.setAttribute('aria-pressed', String(on)); }); draw();
    }));
    Object.values(S).forEach(s => s.addEventListener('input', draw));
    draw();
    return { redraw: draw, onSlide: draw };
  };

  /* ====================================================================
     c11write: generate with the bigram model (the decoding settings side by side)
     ==================================================================== */
  W.c11write = function (el) {
    const n = ++uid, N = 24, PS = [0.5, 0.7, 0.8, 0.9, 0.95, 1], AS = [0, 0.25, 0.5, 0.75, 1, 1.5], DT = 260;
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Write with a tiny language model')}</b><span class="mini">a word-bigram model counted from 15 short sentences; ${N} words after "the"</span></div>
      <div class="bench-b c11-i c11-wr">
        <div><div class="txt" aria-live="off"></div><div class="key"><span><i class="rep" style="background:var(--p-gold-soft)">gold</i> a word pair already used</span><span><i style="background:var(--p-rose-soft)">rose</i> a pair the training text never has</span></div>
          <svg viewBox="0 0 520 132" role="img" aria-labelledby="c11wr-d${n}" style="margin-top:.4em"><desc id="c11wr-d${n}">The six likeliest next words at the current step, with the ones the settings keep in color and the chosen word outlined.</desc></svg></div>
        <div class="panel">
          <div class="btns" role="group" aria-label="Decoding"><button class="btn primary" type="button" data-m="greedy" aria-pressed="true">Greedy</button><button class="btn" type="button" data-m="sample" aria-pressed="false">Sample</button></div>
          ${ctlT(n, 'c11wr-t', 'temperature T', TS.length - 1, 3)}
          ${ctlT(n, 'c11wr-p', 'top-p', PS.length - 1, PS.length - 1)}
          ${ctlT(n, 'c11wr-a', 'frequency penalty', AS.length - 1, 0)}
          <div class="btns"><button class="btn primary" type="button" data-a="go">Generate</button><button class="btn" type="button" data-a="seed">New seed</button></div>
          <div class="metrics"><div><span>repeated pairs</span><b class="m-r">–</b></div><div><span>unseen pairs</span><b class="m-u">–</b></div><div><span>seed</span><b class="m-s">–</b></div></div>
        </div>
      </div>
      <div class="c11-i" style="margin-top:.5em"><div class="say" aria-live="polite"></div></div>`;
    const $ = s => el.querySelector(s), svg = $('svg'), say = el.querySelector('.say'), box = $('.txt');
    const tS = $(`#c11wr-t${n}`), pS = $(`#c11wr-p${n}`), aS = $(`#c11wr-a${n}`);
    let mode = 'greedy', seed = 1, run = null, shown = N, timer = 0, seen = null;
    const opts = () => ({ greedy: mode === 'greedy', T: TS[+tS.value], P: PS[+pS.value], alpha: AS[+aS.value] });
    function compute() { run = L9.generate(opts(), seed, N); }
    function draw() {
      $(`#c11wr-to${n}`).textContent = mode === 'greedy' ? '(greedy)' : TS[+tS.value];
      $(`#c11wr-po${n}`).textContent = mode === 'greedy' ? '(greedy)' : (PS[+pS.value] < 1 ? PS[+pS.value] : 'off');
      $(`#c11wr-ao${n}`).textContent = AS[+aS.value];
      tS.disabled = pS.disabled = mode === 'greedy';
      const w = run.words.slice(0, shown + 1), seenP = {}, cls = w.map(() => '');
      for (let i = 0; i + 1 < w.length; i++) {
        const key = w[i] + ' ' + w[i + 1];
        if (!L9.C[L9.V.indexOf(w[i])][L9.V.indexOf(w[i + 1])]) cls[i + 1] = 'uns'; else if (seenP[key]) cls[i + 1] = 'rep';
        seenP[key] = 1;
      }
      box.innerHTML = w.map((x, i) => `<span class="${cls[i]}${i === w.length - 1 && shown < N ? ' cur' : ''}">${esc(x)}</span>`).join(' ');
      // candidate bars for the step that produced the last word shown
      const st = run.steps[Math.max(0, Math.min(N - 1, shown - 1))], ord = L9.order(st.p).slice(0, 6), chosen = w[w.length - 1];
      const o = [], X = j => 8 + 85 * j, Y = v => 104 - 84 * v;
      o.push(`<text class="sm" x="8" y="12">step ${Math.max(1, shown)}: after "${esc(w[Math.max(0, w.length - 2)])}", the six likeliest words${mode === 'greedy' ? '' : ' (after the temperature)'}</text>`);
      ord.forEach((i, j) => {
        const on = st.mask[i], ch = L9.V[i] === chosen;
        o.push(`<g style="${pal(on ? 'blue' : 'slate')};opacity:${on ? 1 : 0.4}"><rect class="pd" x="${X(j) + 20}" y="${Y(st.p[i]).toFixed(1)}" width="40" height="${(104 - Y(st.p[i])).toFixed(1)}" rx="2"/>` +
          `<text class="pt" x="${X(j) + 40}" y="${(Y(st.p[i]) - 4).toFixed(1)}" text-anchor="middle" style="font-weight:700">${f3(st.p[i])}</text></g>` +
          (ch ? `<rect x="${X(j) + 2}" y="108" width="76" height="20" rx="5" style="fill:none;stroke:var(--p-gold);stroke-width:2.2"/>` : '') +
          `<text class="${on ? 'ink' : 'sm'}" x="${X(j) + 40}" y="122" text-anchor="middle">${esc(L9.V[i])}</text>`);
      });
      svg.innerHTML = o.join('');
      const s = L9.textStats(w);
      $('.m-r').textContent = s.rep; $('.m-u').textContent = s.unseen; $('.m-s').textContent = mode === 'greedy' ? '–' : seed;
      const a = AS[+aS.value];
      say.innerHTML = shown < N ? `<b>Generating:</b> each word is chosen from the bars below, then appended.`
        : mode === 'greedy' ? (a ? `<b>Greedy with a frequency penalty of ${a}:</b> words already used lose ${a} from their logit per use, so the loop ${s.rep > 6 ? 'is weakened but returns' : 'breaks'}.`
          : `<b>Greedy</b> falls into a loop: after "on" comes "the", after "the" comes "cat", after "cat" comes "sat", after "sat" comes "on". Try a frequency penalty, or Sample.`)
          : `<b>Sampling, T = ${TS[+tS.value]}${PS[+pS.value] < 1 ? ', top-p ' + PS[+pS.value] : ''}:</b> ${s.unseen} word pair${s.unseen === 1 ? '' : 's'} the training text never has, ${s.rep} repeated. ${s.unseen > 4 ? 'High temperature reaches into the junk tail; lower T or turn on top-p.' : 'Press New seed for another draw.'}`;
    }
    function stop() { if (timer) { clearInterval(timer); timer = 0; } }
    function go() {
      stop(); compute();
      if (reduced()) { shown = N; draw(); return; }
      shown = 0; draw();
      timer = setInterval(() => { if (!visible(box)) { stop(); shown = N; draw(); return; } shown++; if (shown >= N) stop(); draw(); }, DT);
    }
    function setMode(m) {
      mode = m; el.querySelectorAll('[data-m]').forEach(b => { const on = b.dataset.m === m; b.classList.toggle('primary', on); b.setAttribute('aria-pressed', String(on)); });
      go();
    }
    el.querySelectorAll('[data-m]').forEach(b => b.addEventListener('click', () => setMode(b.dataset.m)));
    [tS, pS, aS].forEach(s => s.addEventListener('input', () => { stop(); compute(); shown = N; draw(); }));
    $('[data-a=go]').addEventListener('click', go);
    $('[data-a=seed]').addEventListener('click', () => { seed++; if (mode === 'greedy') setMode('sample'); else go(); });
    compute(); draw();
    seen = whenSeen(el, () => { if (!reduced()) go(); });
    return { redraw: draw, onSlide: draw, destroy() { stop(); seen && seen.disconnect(); } };
  };
})();
