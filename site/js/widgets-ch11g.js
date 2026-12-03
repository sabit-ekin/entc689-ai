/* Chapter 11 (Transformers and large language models), seventh widget file: Section 11.7 (pretraining).
   c11lib7   a toy language with known probabilities: "the ANIMAL VERB PREP the PLACE ." (16 words), its exact
             entropy, the exact bigram model, a sampler and a bigram softmax model trained by gradient descent.
             tools/figures/fig117.py computes the same numbers in Python (and checks them against this file with node).
   c11surp   surprise, token by token: four sentences scored by the true language or by the previous word only.
   c11train  train the bigram softmax model in the browser: the loss starts at ln 16 and falls to the bigram floor,
             which stays above the entropy of the language.
   c11scale  spend a compute budget: the Chinchilla loss fit (replication by Besiroglu et al., 2024) along C = 6ND.
   Needs widgets-ch11a.js (.c11-wrap) and widgets-ch11b.js (.c11-seg) first.
   Contract: Widgets.NAME(el, ctx) -> { redraw(), onSlide?(), destroy?() }. Fixed height in every state. */
(function () {
  'use strict';
  const root = typeof window !== 'undefined' ? window : globalThis;
  const W = (root.Widgets = root.Widgets || {});
  let uid = 0;
  const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  /* ---------------- the toy language ---------------- */
  function rng(seed) {
    let a = seed >>> 0;
    return () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  }
  const VOC = ['the', 'cat', 'dog', 'bird', 'fox', 'sat', 'ran', 'looked', 'on', 'to', 'at', 'mat', 'tree', 'house', 'road', '.'];
  const CTX = ['<s>'].concat(VOC);                       // 17 contexts: start of sentence and every word
  const ix = w => VOC.indexOf(w), cx = w => CTX.indexOf(w);
  const ANIM = [['cat', 0.4], ['dog', 0.3], ['bird', 0.2], ['fox', 0.1]];
  const VERB = [['sat', 'on', 0.5], ['ran', 'to', 0.25], ['looked', 'at', 0.25]];
  const PLACE = [['mat', 0.25], ['tree', 0.25], ['house', 0.25], ['road', 0.25]];
  const LEN = 7;                                         // the A V P the X .
  function sentences() {
    const out = [];
    ANIM.forEach(([a, pa]) => VERB.forEach(([v, pr, pv]) => PLACE.forEach(([x, px]) =>
      out.push({ w: ['the', a, v, pr, 'the', x, '.'], p: pa * pv * px }))));
    return out;
  }
  // the true next-word distribution at position t (0..6) after the words so far
  function trueNext(prev, t) {
    const d = new Array(VOC.length).fill(0);
    if (t === 0 || t === 4) d[ix('the')] = 1;
    else if (t === 1) ANIM.forEach(([a, p]) => { d[ix(a)] = p; });
    else if (t === 2) VERB.forEach(([v, , p]) => { d[ix(v)] = p; });
    else if (t === 3) { const v = VERB.find(r => r[0] === prev[2]); if (v) d[ix(v[1])] = 1; else VERB.forEach(([, pr, p]) => { d[ix(pr)] += p; }); }
    else if (t === 5) PLACE.forEach(([x, p]) => { d[ix(x)] = p; });
    else d[ix('.')] = 1;
    return d;
  }
  // the exact bigram model: P(next | previous word) under the language
  function bigramExact() {
    const C = CTX.map(() => new Array(VOC.length).fill(0));
    sentences().forEach(s => s.w.forEach((w, t) => { C[cx(t ? s.w[t - 1] : '<s>')][ix(w)] += s.p; }));
    return C.map(r => { const z = r.reduce((a, b) => a + b, 0); return z ? r.map(v => v / z) : r.map(() => 1 / VOC.length); });
  }
  const BIG = bigramExact();
  function lossOf(words, model) {          // per-token losses -ln p (nats); model 'true' or 'bigram'
    return words.map((w, t) => {
      const d = model === 'true' ? trueNext(words, t) : BIG[cx(t ? words[t - 1] : '<s>')];
      const p = d[ix(w)];
      return { p, loss: p > 0 ? -Math.log(p) : Infinity, dist: d };
    });
  }
  const ent = ps => ps.reduce((s, p) => s + (p > 0 ? -p * Math.log(p) : 0), 0);
  const H_TRUE = (ent(ANIM.map(r => r[1])) + ent(VERB.map(r => r[2])) + ent(PLACE.map(r => r[1]))) / LEN;
  const H_BIG = sentences().reduce((s, x) => s + x.p * lossOf(x.w, 'bigram').reduce((a, r) => a + r.loss, 0), 0) / LEN;
  const H_UNI = Math.log(VOC.length);

  function sample(n, seed) {
    const u = rng(seed), out = [];
    const pick = rows => { let r = u(), k = 0; for (; k < rows.length - 1; k++) { r -= rows[k][rows[k].length - 1]; if (r < 0) break; } return rows[k]; };
    for (let i = 0; i < n; i++) {
      const a = pick(ANIM), v = pick(VERB), x = pick(PLACE);
      out.push(['the', a[0], v[0], v[1], 'the', x[0], '.']);
    }
    return out;
  }
  function softmax(v) { const m = Math.max.apply(null, v), e = v.map(x => Math.exp(x - m)), s = e.reduce((a, b) => a + b, 0); return e.map(x => x / s); }

  // a bigram softmax model: one row of 16 logits per context, all zero at the start
  function Bigram(corpus) {
    const N = corpus.length * LEN;
    const cnt = CTX.map(() => new Array(VOC.length).fill(0));
    corpus.forEach(s => s.forEach((w, t) => { cnt[cx(t ? s[t - 1] : '<s>')][ix(w)] += 1; }));
    const nc = cnt.map(r => r.reduce((a, b) => a + b, 0));
    let Wt = CTX.map(() => new Array(VOC.length).fill(0)), steps = 0;
    const P = () => Wt.map(softmax);
    const lossTrain = () => { const Q = P(); let s = 0; cnt.forEach((r, c) => r.forEach((k, j) => { if (k) s -= k * Math.log(Q[c][j]); })); return s / N; };
    const lossLang = () => { const Q = P(); return sentences().reduce((s, x) => s + x.p * x.w.reduce((a, w, t) => a - Math.log(Q[cx(t ? x.w[t - 1] : '<s>')][ix(w)]), 0), 0) / LEN; };
    function step(lr) {
      const Q = P();
      Wt = Wt.map((row, c) => row.map((v, j) => v - lr * (nc[c] * Q[c][j] - cnt[c][j]) / N));
      steps++;
    }
    function generate(seed, k) {
      const u = rng(seed), Q = P(), out = [];
      for (let i = 0; i < k; i++) {
        const s = []; let prev = '<s>';
        for (let t = 0; t < 10; t++) {
          const d = Q[cx(prev)]; let r = u(), j = 0;
          for (; j < d.length - 1; j++) { r -= d[j]; if (r < 0) break; }
          s.push(VOC[j]); prev = VOC[j];
          if (VOC[j] === '.') break;
        }
        out.push(s);
      }
      return out;
    }
    return { step, lossTrain, lossLang, generate, get steps() { return steps; }, N };
  }

  // the Chinchilla loss fit: Besiroglu et al. (2024), Eq. 3 (replication of Hoffmann et al., 2022, Approach 3)
  const FIT = { E: 1.8172, A: 482.01, B: 2085.43, a: 0.3478, b: 0.3658 };
  const lossND = (N, D) => FIT.E + FIT.A / Math.pow(N, FIT.a) + FIT.B / Math.pow(D, FIT.b);
  function optimum(C) {                      // minimise L(N, C/6N) over log N by golden-section search
    let lo = 6, hi = 14; const f = l => lossND(10 ** l, C / (6 * 10 ** l));
    for (let i = 0; i < 120; i++) { const m1 = lo + (hi - lo) * 0.382, m2 = lo + (hi - lo) * 0.618; if (f(m1) < f(m2)) hi = m2; else lo = m1; }
    const N = 10 ** ((lo + hi) / 2), D = C / (6 * N);
    return { N, D, L: lossND(N, D) };
  }

  W.c11lib7 = { rng, VOC, sentences, trueNext, BIG, lossOf, H_TRUE, H_BIG, H_UNI, sample, Bigram, FIT, lossND, optimum };
  if (typeof document === 'undefined') return;

  const G = () => root.GD;
  const reduced = () => (G() && G().reducedMotion) ? G().reducedMotion() : false;
  const f2 = v => (v === Infinity ? '∞' : v.toFixed(2));
  const BUCK = l => (l < 0.05 ? 'teal' : l < 1 ? 'green' : l < 2 ? 'gold' : l < 4 ? 'orange' : 'rose');
  const sci = v => { const e = Math.floor(Math.log10(v)), m = v / 10 ** e; return `${m.toFixed(1)}·10<tspan dy="-5" style="font-size:.75em">${e}</tspan><tspan dy="5"></tspan>`; };
  const big = v => (v >= 1e12 ? (v / 1e12).toFixed(v >= 1e13 ? 0 : 1) + 'T' : v >= 1e9 ? (v / 1e9).toFixed(v >= 1e11 ? 0 : 1) + 'B' : (v / 1e6).toFixed(0) + 'M');

  if (!document.getElementById('c11g-style')) {
    const st = document.createElement('style'); st.id = 'c11g-style';
    st.textContent = `
.c11-su .chips { display: flex; flex-wrap: wrap; gap: .4em; justify-content: center; min-height: 3.6em; align-content: flex-start; }
.c11-su .chip { font: 600 1.15em var(--ui); border: 2px solid var(--pc); background: var(--ps); color: var(--ink); border-radius: 8px; padding: .25em .55em .2em; cursor: pointer; display: grid; justify-items: center; line-height: 1.2; min-width: 3.6em; }
.c11-su .chip small { font: 600 .7em var(--mono); color: var(--ink-2); }
.c11-su .chip[aria-pressed="true"] { outline: 3px solid var(--ink-blue); outline-offset: 1px; }
.c11-su .row, .c11-tr .row, .c11-sc .row { display: flex; flex-wrap: wrap; gap: .4em .8em; align-items: center; justify-content: space-between; }
.c11-su .say, .c11-tr .say, .c11-sc .say { font: 400 .82em/1.45 var(--ui); background: var(--sunk); border-radius: 8px; padding: .45em .7em; overflow: hidden; height: 4.6em; }
.c11-su .say b, .c11-tr .say b, .c11-sc .say b { color: var(--ink); }
.c11-su svg { width: 100%; height: auto; display: block; max-height: 14em; }
.c11-su text { font-size: 14px; }
.c11-su text.mono { font: 600 13.5px var(--mono); }
.c11-tr.bench-b, .c11-sc.bench-b { grid-template-columns: minmax(0, 1.9fr) minmax(0, 1fr); align-items: start; }
.c11-tr svg, .c11-sc svg { width: 100%; height: auto; display: block; max-height: 19em; }
.c11-tr .panel, .c11-sc .panel { display: grid; gap: .6em; }
.c11-tr .smp { font: 500 .8em/1.5 var(--mono); background: var(--sunk); border-radius: 8px; padding: .4em .6em; height: 6.2em; overflow: hidden; }
.c11-tr .smp .bad { color: var(--warn); font-weight: 700; }
.c11-su text, .c11-tr text, .c11-sc text { font: 600 12px var(--ui); fill: var(--ink-2); }
.c11-su text.ink, .c11-tr text.ink, .c11-sc text.ink { fill: var(--ink); }
.c11-su text.sm, .c11-tr text.sm, .c11-sc text.sm { font-size: 11px; font-weight: 500; }
.c11-su .pf, .c11-tr .pf, .c11-sc .pf { fill: var(--ps); stroke: var(--pc); stroke-width: 1.4; }
.c11-su .ps, .c11-tr .ps, .c11-sc .ps { stroke: var(--pc); fill: none; }
.c11-su .pd, .c11-tr .pd, .c11-sc .pd { fill: var(--pc); }
.c11-su .pt, .c11-tr .pt, .c11-sc .pt { fill: var(--pc); }
.c11-sc .metrics, .c11-tr .metrics { margin: 0; }
@container (max-width: 860px) { .c11-tr.bench-b, .c11-sc.bench-b { grid-template-columns: minmax(0, 1fr); } }
@media (max-width: 640px) { .c11-su .say, .c11-tr .say, .c11-sc .say { height: 7.2em; } .c11-su .chips { min-height: 8.4em; } }
`;
    document.head.appendChild(st);
  }
  const pal = n => `--pc:var(--p-${n});--ps:var(--p-${n}-soft)`;

  /* ====================================================================
     c11surp: surprise, token by token
     ==================================================================== */
  W.c11surp = function (el) {
    const SENTS = [['Worked example', 'the dog ran to the tree .'], ['Likely', 'the cat sat on the mat .'],
                   ['Rare', 'the fox looked at the road .'], ['Impossible', 'the mat sat on the cat .']];
    const n = ++uid;
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Surprise, token by token')}</b><span class="mini">a toy language of 16 words with known probabilities</span></div>
      <div class="c11-wrap c11-su">
        <div class="row">
          <div class="c11-seg" role="group" aria-label="Sentence">${SENTS.map((s, i) => `<button class="btn" type="button" data-s="${i}" aria-pressed="${i === 0}">${s[0]}</button>`).join('')}</div>
          <div class="c11-seg" role="group" aria-label="What the model sees"><button class="btn" type="button" data-m="true" aria-pressed="true">All words so far</button><button class="btn" type="button" data-m="bigram" aria-pressed="false">Previous word only</button></div>
        </div>
        <div class="chips" role="group" aria-label="Tokens; choose one to see what the model expected there"></div>
        <svg viewBox="0 0 720 222" role="img" aria-labelledby="c11su-d${n}"><desc id="c11su-d${n}">Bars: the probability the model gave to each possible next word at the chosen position, with its natural log. The word that actually came is outlined.</desc></svg>
        <div class="say" aria-live="polite"></div>
      </div>`;
    const $ = s => el.querySelector(s), chips = $('.chips'), svg = $('svg'), say = $('.say');
    let si = 0, model = 'true', pos = 2;
    function draw() {
      const words = SENTS[si][1].split(' '), L = lossOf(words, model);
      const tot = L.reduce((a, r) => a + r.loss, 0), mean = tot / LEN;
      chips.innerHTML = words.map((w, t) => `<button class="chip" type="button" data-t="${t}" aria-pressed="${t === pos}" style="${pal(BUCK(L[t].loss))}" aria-label="${esc(w)}: loss ${f2(L[t].loss)}">${esc(w)}<small>${f2(L[t].loss)}</small></button>`).join('');
      chips.querySelectorAll('.chip').forEach(b => b.addEventListener('click', () => { pos = +b.dataset.t; draw(); }));
      const d = L[pos].dist.map((p, j) => [VOC[j], p]).filter(r => r[1] > 0).sort((a, b) => b[1] - a[1]);
      const ctx = model === 'true' ? (pos ? words.slice(0, pos).join(' ') : '(start)') : (pos ? words[pos - 1] : '(start)');
      const p = [];
      p.push(`<text class="ink" x="8" y="18" style="font-weight:700">After “${esc(ctx)}”, the model expected:</text>`);
      const bx = 96, bw = 380, rh = 23;
      d.slice(0, 8).forEach(([w, pr], k) => {
        const y = 30 + k * rh, hit = w === words[pos];
        p.push(`<text x="${bx - 8}" y="${y + 15}" text-anchor="end" class="${hit ? 'ink' : ''}"${hit ? ' style="font-weight:800"' : ''}>${esc(w)}</text>`);
        p.push(`<rect x="${bx}" y="${y + 2}" width="${bw}" height="${rh - 6}" rx="3" style="fill:var(--sunk)"/>`);
        p.push(`<g style="${pal(hit ? 'blue' : 'slate')}"><rect class="pd" x="${bx}" y="${y + 2}" width="${(bw * pr).toFixed(1)}" height="${rh - 6}" rx="3" style="opacity:${hit ? 1 : 0.55}"/></g>`);
        if (hit) p.push(`<rect x="${bx - 2}" y="${y}" width="${bw + 4}" height="${rh - 2}" rx="4" style="fill:none;stroke:var(--ink);stroke-width:1.5"/>`);
        p.push(`<text x="${bx + bw + 12}" y="${y + 15}" class="ink mono">p = ${pr.toFixed(3)}  ln p = ${Math.log(pr).toFixed(2)}</text>`);
      });
      if (!(L[pos].p > 0)) p.push(`<text x="${bx}" y="${30 + Math.min(d.length, 8) * rh + 16}" style="font-weight:700;fill:var(--warn)">“${esc(words[pos])}” is not on the list: p = 0, loss = ∞</text>`);
      p.push(`<text class="ink" x="712" y="18" text-anchor="end" style="font-weight:700">loss: sum ${f2(tot)} · per token ${f2(mean)} · perplexity ${tot === Infinity ? '∞' : Math.exp(mean).toFixed(2)}</text>`);
      svg.innerHTML = p.join('');
      const lp = L[pos];
      say.innerHTML = lp.p === 1 ? `<b>${esc(words[pos])}: loss 0.</b> Only one word can come here, so the model is certain and not surprised at all.`
        : lp.p > 0 ? `<b>${esc(words[pos])}: p = ${lp.p.toFixed(3)}, loss −ln ${lp.p.toFixed(3)} = ${lp.loss.toFixed(2)}.</b> ${d.length} words were possible. ${model === 'bigram' && words[pos - 1] === 'the' ? 'Seeing only “the”, the model cannot tell an animal slot from a place slot, so it spreads its bet over 8 words.' : 'The less likely the word, the larger the loss.'}`
        : `<b>${esc(words[pos])}: p = 0, loss = ∞.</b> This word never appears here in the language. A real model with a softmax never gives exactly 0, but a tiny p still costs many nats.`;
    }
    el.querySelectorAll('[data-s]').forEach(b => b.addEventListener('click', () => {
      si = +b.dataset.s; el.querySelectorAll('[data-s]').forEach(x => x.setAttribute('aria-pressed', String(x === b)));
      const L = lossOf(SENTS[si][1].split(' '), model); pos = L.findIndex(r => r.loss === Math.max.apply(null, L.map(q => q.loss))); draw();
    }));
    el.querySelectorAll('[data-m]').forEach(b => b.addEventListener('click', () => {
      model = b.dataset.m; el.querySelectorAll('[data-m]').forEach(x => x.setAttribute('aria-pressed', String(x === b))); draw();
    }));
    draw();
    return { redraw: draw, onSlide() { draw(); } };
  };

  /* ====================================================================
     c11train: train a bigram model on the toy language
     ==================================================================== */
  W.c11train = function (el) {
    const CORPUS = sample(300, 1107), MAXS = 300, n = ++uid;
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Train a tiny language model')}</b><span class="mini">300 sentences, 2,100 tokens, one row of 16 logits per previous word</span></div>
      <div class="bench-b c11-tr">
        <div><svg viewBox="0 0 520 300" role="img" aria-labelledby="c11tr-d${n}"><desc id="c11tr-d${n}">Loss per token against training steps. Dashed lines: ln 16 for a model that has learned nothing, the best a previous-word model can do, and the entropy of the language. Two curves: the loss on the 300 training sentences and on the whole language.</desc></svg></div>
        <div class="panel">
          <div class="ctl"><div class="r"><label for="c11tr-lr${n}">learning rate</label><output id="c11tr-lo${n}">20</output></div><input type="range" id="c11tr-lr${n}" min="1" max="60" step="1" value="20"></div>
          <div class="btns"><button class="btn primary" type="button" data-a="go">Train</button><button class="btn" type="button" data-a="step">+10 steps</button><button class="btn" type="button" data-a="reset">Reset</button></div>
          <div class="metrics"><div><span>step</span><b class="m-s">0</b></div><div><span>loss (language)</span><b class="m-l">–</b></div><div><span>perplexity</span><b class="m-p">–</b></div></div>
          <div class="smp" aria-live="polite"></div>
        </div>
      </div>
      <div class="c11-tr" style="margin-top:.5em"><div class="say" aria-live="polite"></div></div>`;
    const $ = s => el.querySelector(s), svg = $('svg'), say = el.querySelector('.say'), lr = $(`#c11tr-lr${n}`), lo = $(`#c11tr-lo${n}`), goB = $('[data-a=go]');
    let M, hist, timer = 0;
    const X = s => 52 + 450 * s / MAXS, Y = l => 20 + 240 * (1 - l / 3);
    function reset() { stop(); M = Bigram(CORPUS); hist = [[M.lossTrain(), M.lossLang()]]; draw(); }
    function adv(k) { for (let i = 0; i < k && M.steps < MAXS; i++) { M.step(+lr.value); hist.push([M.lossTrain(), M.lossLang()]); } }
    function draw() {
      const p = [];
      for (let l = 0; l <= 3; l += 0.5) {
        p.push(`<line x1="52" x2="502" y1="${Y(l)}" y2="${Y(l)}" style="stroke:var(--line);stroke-width:1"/>`);
        p.push(`<text class="sm" x="46" y="${Y(l) + 4}" text-anchor="end">${l.toFixed(1)}</text>`);
      }
      for (let s = 0; s <= MAXS; s += 100) p.push(`<text class="sm" x="${X(s)}" y="278" text-anchor="middle">${s}</text>`);
      p.push(`<text class="sm" x="277" y="296" text-anchor="middle">training step</text>`);
      p.push(`<text class="sm" x="12" y="140" text-anchor="middle" transform="rotate(-90 12 140)">loss per token (nats)</text>`);
      [[H_UNI, 'slate', `ln 16 = ${H_UNI.toFixed(2)}: knows nothing`], [H_BIG, 'orange', `previous word only: ${H_BIG.toFixed(2)}`], [H_TRUE, 'green', `the language itself: ${H_TRUE.toFixed(2)}`]].forEach(([v, c, t]) => {
        p.push(`<g style="${pal(c)}"><line class="ps" x1="52" x2="502" y1="${Y(v)}" y2="${Y(v)}" style="stroke-dasharray:6 4;stroke-width:1.6"/><text class="pt" x="500" y="${Y(v) - 5}" text-anchor="end">${t}</text></g>`);
      });
      const path = k => hist.map((h, s) => `${s ? 'L' : 'M'}${X(s).toFixed(1)},${Y(h[k]).toFixed(1)}`).join('');
      p.push(`<g style="${pal('blue')}"><path class="ps" d="${path(1)}" style="stroke-width:2.6"/></g>`);
      p.push(`<g style="${pal('purple')}"><path class="ps" d="${path(0)}" style="stroke-width:1.6;stroke-dasharray:2 3"/></g>`);
      p.push(`<g style="${pal('blue')}"><text class="pt" x="60" y="${Y(0.18)}">— whole language</text></g><g style="${pal('purple')}"><text class="pt" x="200" y="${Y(0.18)}">··· 300 training sentences</text></g>`);
      svg.innerHTML = p.join('');
      const h = hist[hist.length - 1];
      $('.m-s').textContent = M.steps; $('.m-l').textContent = h[1].toFixed(3); $('.m-p').textContent = Math.exp(h[1]).toFixed(2);
      const smp = M.generate((M.steps * 7919 + 13) >>> 0, 3);
      const ok = s => s.length === LEN && sentences().some(x => x.w.join(' ') === s.join(' '));
      $('.smp').innerHTML = '<span class="mini">three sentences sampled from the model now:</span><br>' + smp.map(s => `<span class="${ok(s) ? '' : 'bad'}">${esc(s.join(' '))}</span>`).join('<br>');
      say.innerHTML = M.steps === 0 ? `<b>Step 0.</b> All logits are 0, so every word gets p = 1/16 and the loss is ln 16 = ${H_UNI.toFixed(2)}. Press Train.`
        : M.steps < MAXS ? `<b>Step ${M.steps}.</b> Each step moves every logit against its gradient, p − (observed frequency). The loss falls fast at first, then slowly.`
        : `<b>Done.</b> The model is close to its floor, ${H_BIG.toFixed(2)}: with only the previous word, “the” could start an animal or a place. Sentences in orange are not in the language (wrong slot after “the”). Only more context closes the gap to ${H_TRUE.toFixed(2)}.`;
      goB.textContent = timer ? 'Pause' : (M.steps >= MAXS ? 'Trained' : 'Train');
    }
    function stop() { if (timer) { clearInterval(timer); timer = 0; } }
    function go() {
      if (timer) { stop(); draw(); return; }
      if (M.steps >= MAXS) return;
      if (reduced()) { adv(MAXS); draw(); return; }
      timer = setInterval(() => { if (!svg.isConnected || !svg.getClientRects().length) { stop(); draw(); return; } adv(3); if (M.steps >= MAXS) stop(); draw(); }, 50);
      draw();
    }
    goB.addEventListener('click', go);
    $('[data-a=step]').addEventListener('click', () => { adv(10); draw(); });
    $('[data-a=reset]').addEventListener('click', reset);
    lr.addEventListener('input', () => { lo.textContent = lr.value; });
    reset();
    return { redraw: draw, onSlide() { draw(); }, destroy: stop };
  };

  /* ====================================================================
     c11scale: spend a compute budget (C = 6ND)
     ==================================================================== */
  W.c11scale = function (el) {
    const n = ++uid;
    const PRE = [['Gopher and Chinchilla', Math.log10(5.88e23)], ['Llama 3 405B', Math.log10(3.8e25)], ['A small lab', 21]];
    const PTS = [['Gopher', 280e9, 300e9, 'rose'], ['Chinchilla', 70e9, 1.4e12, 'teal']];
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Spend a compute budget')}</b><span class="mini">loss fit of Besiroglu et al. (2024) · C = 6ND</span></div>
      <div class="bench-b c11-sc">
        <div><svg viewBox="0 0 520 300" role="img" aria-labelledby="c11sc-d${n}"><desc id="c11sc-d${n}">Predicted loss against model size on a log axis, for a fixed compute budget: a bigger model sees fewer tokens. The curve has a minimum, the compute-optimal size. A second marker shows the model size you chose.</desc></svg></div>
        <div class="panel">
          <div class="ctl"><div class="r"><label for="c11sc-c${n}">compute C (FLOPs)</label><output id="c11sc-co${n}"></output></div><input type="range" id="c11sc-c${n}" min="19" max="26" step="any" value="23.7694"></div>
          <div class="ctl"><div class="r"><label for="c11sc-n${n}">your model size N</label><output id="c11sc-no${n}"></output></div><input type="range" id="c11sc-n${n}" min="7" max="13" step="0.001" value="11.447"></div>
          <div class="btns">${PRE.map((q, i) => `<button class="btn" type="button" data-p="${i}">${q[0]}</button>`).join('')}</div>
          <div class="metrics"><div><span>best size</span><b class="m-n"></b></div><div><span>tokens</span><b class="m-d"></b></div><div><span>tokens per parameter</span><b class="m-r"></b></div></div>
        </div>
      </div>
      <div class="c11-sc" style="margin-top:.5em"><div class="say" aria-live="polite"></div></div>`;
    const $ = s => el.querySelector(s), svg = $('svg'), say = el.querySelector('.say'), cS = $(`#c11sc-c${n}`), nS = $(`#c11sc-n${n}`);
    const X = l => 50 + 455 * (l - 7) / 6, LY0 = 1.7, LY1 = 3.4, Y = v => 22 + 228 * (LY1 - Math.min(LY1, v)) / (LY1 - LY0);
    function draw() {
      const C = 10 ** +cS.value, ln = +nS.value, o = optimum(C), Nm = 10 ** ln, Dm = C / (6 * Nm), Lm = lossND(Nm, Dm);
      const p = [];
      for (let v = 2; v <= 3.4; v += 0.2) { p.push(`<line x1="50" x2="505" y1="${Y(v)}" y2="${Y(v)}" style="stroke:var(--line)"/><text class="sm" x="44" y="${Y(v) + 4}" text-anchor="end">${v.toFixed(1)}</text>`); }
      for (let l = 7; l <= 13; l++) p.push(`<text class="sm" x="${X(l)}" y="276" text-anchor="middle">${big(10 ** l)}</text>`);
      p.push(`<text class="sm" x="277" y="294" text-anchor="middle">model size N (parameters, log scale)</text>`);
      p.push(`<text class="sm" x="12" y="136" text-anchor="middle" transform="rotate(-90 12 136)">predicted loss</text>`);
      let d = '', pen = false;
      for (let l = 7; l <= 13.0001; l += 0.025) { const N = 10 ** l, v = lossND(N, C / (6 * N)); if (v > LY1) { pen = false; continue; } d += `${pen ? 'L' : 'M'}${X(l).toFixed(1)},${Y(v).toFixed(1)}`; pen = true; }
      p.push(`<g style="${pal('blue')}"><path class="ps" d="${d}" style="stroke-width:2.6"/></g>`);
      p.push(`<g style="${pal('blue')}"><circle class="pd" cx="${X(Math.log10(o.N))}" cy="${Y(o.L)}" r="6"/><text class="pt" x="${X(Math.log10(o.N))}" y="${Y(o.L) + 24}" text-anchor="middle" style="font-weight:700">best ${o.L.toFixed(3)}</text></g>`);
      p.push(`<g style="${pal('orange')}"><circle class="pf" cx="${X(ln)}" cy="${Y(Lm)}" r="7"/><text class="pt" x="${X(ln)}" y="${Math.max(14, Y(Lm) - 14)}" text-anchor="middle" style="font-weight:700">you ${Lm >= LY1 ? '> 3.4' : Lm.toFixed(3)}</text></g>`);
      const near = Math.abs(+cS.value - 23.7694) < 0.15;
      if (near) PTS.forEach(([nm, N, D, c]) => { const L = lossND(N, D), x = X(Math.log10(N)), y = Y(L); p.push(`<g style="${pal(c)}"><rect class="pd" x="${x - 4.5}" y="${y - 4.5}" width="9" height="9"/><line class="ps" x1="${x}" y1="${y + 5}" x2="${x + (nm === 'Gopher' ? 30 : -30)}" y2="${y + 34}" style="stroke-width:1.2"/><text class="pt" x="${x + (nm === 'Gopher' ? 33 : -33)}" y="${y + 46}" text-anchor="${nm === 'Gopher' ? 'start' : 'end'}" style="font-weight:700">${nm} ${L.toFixed(3)}</text></g>`); });
      p.push(`<text class="ink" x="505" y="14" text-anchor="end">C = ${sci(C)} FLOPs</text>`);
      svg.innerHTML = p.join('');
      $(`#c11sc-co${n}`).innerHTML = sci(C).replace(/<tspan dy="-5" style="font-size:.75em">(\d+)<\/tspan><tspan dy="5"><\/tspan>/, '<sup>$1</sup>');
      $(`#c11sc-no${n}`).textContent = big(Nm);
      $('.m-n').textContent = big(o.N); $('.m-d').textContent = big(o.D); $('.m-r').textContent = (o.D / o.N).toFixed(1);
      const gap = Lm - o.L;
      say.innerHTML = `<b>Your model: ${big(Nm)} parameters on ${big(Dm)} tokens (${(Dm / Nm).toFixed(1)} per parameter), loss ${Lm.toFixed(3)}.</b> ` +
        (gap < 0.005 ? 'That is at the bottom of the curve: the budget is split well.' : Nm > o.N ? `Too big for this budget: it sees too few tokens. ${(gap).toFixed(3)} above the best.` : `Too small: more tokens cannot make up for the missing parameters. ${(gap).toFixed(3)} above the best.`) +
        (near ? ' Gopher (280B on 300B tokens) and Chinchilla (70B on 1.4T) used about this budget.' : '');
    }
    cS.addEventListener('input', draw); nS.addEventListener('input', draw);
    el.querySelectorAll('[data-p]').forEach(b => b.addEventListener('click', () => {
      const q = PRE[+b.dataset.p]; cS.value = q[1]; nS.value = q[0] === 'Llama 3 405B' ? Math.log10(405e9) : q[0] === 'A small lab' ? 9 : Math.log10(280e9); draw();
    }));
    draw();
    return { redraw: draw, onSlide() { draw(); } };
  };
})();
