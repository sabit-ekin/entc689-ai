/* Chapter 11 (Transformers and large language models), third widget file: Section 11.3 (multi-head attention).
   c11mha    three hand-built heads on "The animal didn't cross the street because it was too tired/wide":
             head 1 = the 11.2 head (what "it" refers to), head 2 = the word before, head 3 = the word after.
             Arcs from a chosen word, the three weight matrices side by side.
   c11split  one seeded random layer, d = 12, T = 6: cut Q and K into h blocks of d_k = d/h columns and see the h
             attention patterns; the number of parameters and the work for the scores do not change with h.
   The numbers match tools/figures/fig113.py (same construction, same seeded and rounded matrices).
   Needs widgets-ch11a.js (styles) and widgets-ch11b.js (W.c11lib2.toyHead) first.
   Contract: Widgets.NAME(el, ctx) -> { redraw(), onSlide?(), destroy?() }. Fixed height in every state. */
(function () {
  'use strict';
  const root = typeof window !== 'undefined' ? window : globalThis;
  const W = (root.Widgets = root.Widgets || {});
  let uid = 0;
  const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const softmax = z => { const m = Math.max(...z), e = z.map(v => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0); return e.map(v => v / s); };
  const attnA = (Q, K) => { const dk = Q[0].length; return Q.map(q => softmax(K.map(k => q.reduce((s, v, i) => s + v * k[i], 0) / Math.sqrt(dk)))); };

  /* ---------------- the three heads (same as fig113.py) ---------------- */
  const S_POS = 15, NT = 11;
  // heads 2 and 3 only use the position one-hot: the query of word t is S_POS times the one-hot of its target
  function posHead(next) {
    const P = Array.from({ length: NT }, (_, i) => Array.from({ length: NT }, (_, j) => (i === j ? 1 : 0)));
    const Q = P.map((_, t) => { const tg = next ? Math.min(t + 1, NT - 1) : Math.max(t - 1, 0); return P[tg].map(v => v * S_POS); });
    return attnA(Q, P);
  }
  const H2 = posHead(false), H3 = posHead(true);
  function heads(ending) {
    const lib = W.c11lib2;
    const h1 = lib.toyHead(ending);
    return { words: h1.words, A: [h1.A, H2, H3] };
  }
  /* ---------------- the random layer for c11split (fig113.py, seed 113, rounded) ---------------- */
  const SX = [[1.59,0.53,-0.06,-2.24,0.99,2.45,2.48,0.5,-0.61,0.93,-2.01,-0.48],[0.64,0.47,0.39,-1.49,-1.92,0.29,0.96,-0.34,-1.16,0.38,1.29,0.06],[-0.92,1.98,1.05,-0.24,-0.04,-0.84,1.47,-0.64,-1.14,-0.06,2.28,-3.23],[-1.33,0.93,0.41,0.22,0.12,-0.3,0.48,0.42,-0.23,-1.2,-0.7,-1.57],[0.51,0.02,0.87,1.42,-0.07,0.68,-0.28,0.7,-1.21,0.13,-0.33,0.5],[0.18,-1.09,1.6,0.15,-0.79,0.75,-0.65,-1.08,1.25,0.61,-0.95,0]];
  const SWQ = [[0.29,0.06,0.13,0,0.18,0.39,0.15,-0.04,-0.06,0.11,-0.01,0.16],[0.15,0.15,0.09,0.25,0.29,-0.73,-0.38,0.03,0.15,0.18,-0.25,-0.13],[-0.25,0.27,0,-0.45,-0.02,-0.12,0.23,-0.11,-0.14,-0.09,0.25,-0.21],[-0.1,-0.16,-0.04,0.26,0.14,0.38,0.13,-0.03,0.37,-0.04,0.39,0.1],[-0.25,0.32,0.05,0.18,0.15,-0.01,-0.2,0.27,-0.1,-0.08,-0.36,0.11],[0.13,-0.62,-0.55,-0.29,-0.12,-0.02,-0.15,0.27,0.2,-0.3,0.1,-0.02],[-0.08,-0.25,0.06,-0.14,-0.53,0.12,-0.05,0,-0.33,-0.24,-0.19,0.13],[0.14,-0.08,0.72,-0.13,-0.4,0.26,-0.26,-0.19,0.15,-0.36,-0.09,0.04],[0.13,0.22,-0.13,0.22,-0.46,-0.24,-0.13,-0.07,0,0.25,0.12,0.25],[0.1,-0.45,0.46,0.18,-0.11,-0.19,0.08,-0.03,0.21,0.38,0.11,0.38],[0.43,0.05,0.13,-0.01,-0.12,-0.12,-0.36,-0.09,-0.15,0.12,0.18,-0.07],[-0.19,-0.03,-0.12,-0.09,0.35,0.24,0.05,0.2,-0.05,-0.24,-0.2,-0.13]];
  const SWK = [[-0.2,0.2,0.1,-0.09,0.06,-0.02,0.17,0.43,-0.34,0.22,-0.09,-0.17],[-0.17,0.46,-0.14,0.37,0.05,-0.17,0.08,0.38,0.35,-0.1,0.12,0.07],[0,0.1,0.14,-0.14,0.25,-0.21,0.04,0.38,-0.06,-0.03,0.2,-0.05],[-0.32,-0.09,-0.14,-0.21,-0.41,0.3,0.03,-0.2,-0.09,-0.11,-0.14,0.17],[0.18,-0.3,-0.28,-0.2,-0.33,0.83,-0.03,0.04,0.22,-0.2,-0.37,0.33],[-0.21,0.19,-0.11,0.6,0.25,0.04,-0.29,-0.14,-0.45,-0.14,-0.32,0.19],[0.09,0.04,0.7,0.02,0.21,0.12,-0.14,-0.25,0.42,-0.27,0.06,-0.12],[0.14,0.42,-0.28,0.07,0.29,-0.2,-0.34,-0.09,-0.09,0.11,-0.4,0.03],[-0.45,0.03,-0.08,-0.64,0.11,-0.2,0.3,0.12,-0.35,-0.38,-0.11,-0.33],[0.57,0.21,-0.09,0.03,-0.15,0.07,-0.42,-0.13,0.08,-0.35,-0.02,-0.19],[0.28,0.19,-0.39,-0.44,-0.16,0.42,0.36,0.23,0.04,-0.03,0.2,0.07],[-0.24,-0.16,0.21,0.41,0.03,-0.35,-0.14,-0.22,0.16,0.04,-0.25,0.39]];
  const SWORDS = ['the', 'cat', 'sat', 'on', 'the', 'mat'], SD = 12, ST = 6, HS = [1, 2, 3, 4, 6, 12];
  const matmul = (A, B) => A.map(r => B[0].map((_, j) => r.reduce((s, v, k) => s + v * B[k][j], 0)));
  const SQ = matmul(SX, SWQ), SK = matmul(SX, SWK);
  function splitHeads(h) {
    const dk = SD / h, out = [];
    for (let k = 0; k < h; k++) {
      const cut = M => M.map(r => r.slice(k * dk, (k + 1) * dk));
      out.push(attnA(cut(SQ), cut(SK)));
    }
    return out;
  }
  W.c11lib3 = { heads, splitHeads, S_POS, H2, H3, SX, SWQ, SWK };
  if (typeof document === 'undefined') return;

  const PAL = ['p-blue', 'p-teal', 'p-gold', 'p-purple', 'p-orange', 'p-green', 'p-rose', 'p-slate'];
  const HC = ['p-blue', 'p-teal', 'p-gold'], HN = ['refers to', 'word before', 'word after'];

  if (!document.getElementById('c11c-style')) {
    const st = document.createElement('style'); st.id = 'c11c-style';
    st.textContent = `
.c11-mh > svg { max-height: 18.5em; }
.c11-mh svg .pf, .c11-sp svg .pf { fill: var(--ps); stroke: var(--pc); stroke-width: 1.4; }
.c11-mh svg .ps { stroke: var(--pc); fill: none; }
.c11-mh rect.cell { cursor: pointer; }
.c11-mh .sel { fill: none; stroke: var(--ink); stroke-width: 1.6; }
.c11-mh .dim { opacity: .28; }
.c11-mh select { font: 600 .9em var(--mono); padding: .15em .25em; border-radius: 6px; border: 1px solid var(--line); background: var(--surface); color: var(--ink); }
.c11-mh .lab { font: 600 .8em var(--ui); color: var(--ink-2); display: flex; gap: .5em; align-items: center; flex-wrap: wrap; }
.c11-mh .say, .c11-sp .say { font: 400 .82em/1.45 var(--ui); background: var(--sunk); border-radius: 8px; padding: .45em .7em; height: 4.4em; overflow: hidden; }
.c11-sp .say { height: 7.4em; }
@media (max-width: 640px) { .c11-mh .say { height: 8.8em; } .c11-sp .say { height: 11.4em; } }
.c11-sp svg { width: 100%; height: auto; display: block; max-height: 17em; }
`;
    document.head.appendChild(st);
  }

  /* ====================================================================
     c11mha: three heads, three questions
     ==================================================================== */
  W.c11mha = function (el) {
    const id = 'c11m-' + (++uid);
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Three heads, three questions')}</b><span class="mini">hand-built heads; positions given as one-hot</span></div>
      <div class="c11-wrap c11-mh">
        <div class="lab">Show: <span class="c11-seg">${HN.map((n, k) => `<button class="btn" type="button" data-h="${k}" aria-pressed="false">Head ${k + 1}</button>`).join('')}<button class="btn" type="button" data-h="3" aria-pressed="true">All three</button></span>
          <span style="margin-left:.6em">Ending:</span><span class="c11-seg"><button class="btn" type="button" data-e="tired" aria-pressed="true">tired</button><button class="btn" type="button" data-e="wide" aria-pressed="false">wide</button></span>
          <label for="${id}-q" style="margin-left:.6em">Word</label><select id="${id}-q"></select></div>
        <svg viewBox="0 0 720 300" role="img" aria-label="Top: the sentence, with curved lines from the chosen word to the words it reads, one color per head and thicker for larger weights. Bottom: the attention weight matrix of each of the three heads; click a row to choose a word."></svg>
        <div class="say" aria-live="polite"></div>
      </div>`;
    const $ = s => el.querySelector(s), svg = $('svg'), sel = $(`#${id}-q`);
    let ending = 'tired', show = 3, qi = 7;
    function draw() {
      const M = heads(ending), words = M.words, n = words.length;
      if (!sel.options.length) sel.innerHTML = words.map((w, i) => `<option value="${i}">${i + 1}. ${esc(w)}</option>`).join('');
      sel.options[10].textContent = `11. ${ending}`; sel.value = String(qi);
      const widths = words.map(w => Math.max(34, 7.6 * w.length + 16)), gap = 6;
      const tot = widths.reduce((a, b) => a + b, 0) + gap * (n - 1), x0 = (720 - tot) / 2, xs = [];
      let x = x0; widths.forEach(w => { xs.push(x + w / 2); x += w + gap; });
      const yW = 132, p = [];
      const list = show === 3 ? [0, 1, 2] : [show];
      list.forEach(k => {
        const row = M.A[k][qi];
        row.forEach((a, j) => {
          if (a < 0.02) return;
          const sw = (0.6 + 7 * a).toFixed(1), op = (0.25 + 0.75 * Math.min(1, a / 0.7)).toFixed(2), off = (k - 1) * 4;
          if (j === qi) {
            p.push(`<g class="${HC[k]}"><path class="ps" d="M${(xs[j] - 9 + off).toFixed(1)},${yW - 15} c-6,-26 24,-26 18,0" style="fill:none;stroke-width:${sw};opacity:${op}"/></g>`);
          } else {
            const hgt = Math.min(112, 16 + 0.2 * Math.abs(xs[j] - xs[qi])) + k * 5;
            p.push(`<g class="${HC[k]}"><path class="ps" d="M${(xs[qi] + off).toFixed(1)},${yW - 15} C${(xs[qi] + off).toFixed(1)},${(yW - 15 - hgt).toFixed(1)} ${xs[j].toFixed(1)},${(yW - 15 - hgt).toFixed(1)} ${xs[j].toFixed(1)},${yW - 15}" style="fill:none;stroke-width:${sw};opacity:${op}"/></g>`);
          }
        });
      });
      words.forEach((w, j) => {
        const top = list.map(k => M.A[k][qi][j]).reduce((a, b) => Math.max(a, b), 0);
        const cls = j === qi ? 'p-maroon' : (top > 0.3 ? HC[list[list.map(k => M.A[k][qi][j]).indexOf(top)]] : 'p-slate');
        p.push(`<g class="${cls}"><rect class="pf" x="${(xs[j] - widths[j] / 2).toFixed(1)}" y="${yW - 14}" width="${widths[j].toFixed(1)}" height="28" rx="6"/></g>`);
        p.push(`<text class="c11-svgt" x="${xs[j].toFixed(1)}" y="${yW + 5}" text-anchor="middle" style="${j === qi ? 'font-weight:700' : 'font-weight:500'}">${esc(w)}</text>`);
      });
      // three heat maps
      const cs = 10.2, mw = n * cs, gx = [70, 305, 540], gy = 176;
      [0, 1, 2].forEach(k => {
        const on = show === 3 || show === k, A = M.A[k], X0 = gx[k];
        const g = [`<g class="${on ? '' : 'dim'}"><text class="c11-svgt" x="${X0}" y="${gy - 10}">Head ${k + 1} · ${HN[k]}</text>`];
        A.forEach((row, i) => row.forEach((a, j) => g.push(`<g class="${HC[k]}"><rect class="cell" data-i="${i}" x="${(X0 + j * cs).toFixed(1)}" y="${(gy + i * cs).toFixed(1)}" width="${(cs - 0.8).toFixed(1)}" height="${(cs - 0.8).toFixed(1)}" style="fill:var(--pc);fill-opacity:${(0.06 + 0.94 * Math.min(1, a / 0.75)).toFixed(3)}"/></g>`)));
        g.push(`<rect class="sel" x="${X0 - 1.2}" y="${(gy + qi * cs - 1.2).toFixed(1)}" width="${(mw + 1.6).toFixed(1)}" height="${(cs + 1.6).toFixed(1)}" rx="2" style="fill:none;stroke:var(--ink);stroke-width:1.6"/></g>`);
        p.push(g.join(''));
      });
      p.push(`<text class="c11-svgt s" x="${gx[0] - 8}" y="${gy + 8}" text-anchor="end">rows:</text><text class="c11-svgt s" x="${gx[0] - 8}" y="${gy + 22}" text-anchor="end">words</text><text class="c11-svgt s" x="${gx[0] - 8}" y="${gy + 36}" text-anchor="end">in order</text>`);
      svg.innerHTML = p.join('');
      const parts = [0, 1, 2].map(k => {
        const row = M.A[k][qi], b = row.indexOf(Math.max(...row)), flat = Math.max(...row) - Math.min(...row) < 1e-6;
        return `Head ${k + 1} (${HN[k]}): ${flat ? 'equal weights, ' + row[0].toFixed(2) + ' each' : `<b>${esc(words[b])}</b> ${row[b].toFixed(2)}`}`;
      });
      $('.say').innerHTML = `<b>${esc(words[qi])}</b>. ${parts.join(' · ')}. Each head answers its own question, and the outputs are kept side by side.`;
      el.querySelectorAll('[data-h]').forEach(b => b.setAttribute('aria-pressed', String(+b.dataset.h === show)));
      el.querySelectorAll('[data-e]').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.e === ending)));
    }
    svg.addEventListener('click', e => { const i = e.target.getAttribute && e.target.getAttribute('data-i'); if (i !== null && i !== undefined) { qi = +i; draw(); } });
    sel.addEventListener('change', () => { qi = +sel.value; draw(); });
    el.querySelectorAll('[data-h]').forEach(b => b.addEventListener('click', () => { show = +b.dataset.h; draw(); }));
    el.querySelectorAll('[data-e]').forEach(b => b.addEventListener('click', () => { ending = b.dataset.e; draw(); }));
    draw();
    return { redraw: draw };
  };

  /* ====================================================================
     c11split: more heads, same layer
     ==================================================================== */
  W.c11split = function (el) {
    const id = 'c11p-' + (++uid);
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'More heads, same layer')}</b><span class="mini">random weights, d = 12, six tokens</span></div>
      <div class="bench-b c11-sp">
        <div><svg viewBox="0 0 470 300" role="img" aria-label="Left: the query and key matrices, six rows by twelve columns, cut into h colored blocks of d_k columns. Right: one six-by-six attention weight matrix per head."></svg></div>
        <div class="panel">
          <div class="ctl"><div class="r"><label for="${id}-h">Number of heads h</label><output for="${id}-h"></output></div><input type="range" id="${id}-h" min="0" max="5" step="1" value="2"></div>
          <div class="metrics"><div><span>d<sub>k</sub> = d / h</span><b class="m0"></b></div><div><span>Weights (biases)</span><b class="m1"></b></div><div><span>Attention weights stored</span><b class="m2"></b></div></div>
          <div class="say" aria-live="polite"></div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s), hIn = $(`#${id}-h`), hOut = $(`output[for="${id}-h"]`), svg = $('svg');
    function draw() {
      const h = HS[+hIn.value], dk = SD / h, As = splitHeads(h), p = [];
      hOut.textContent = String(h);
      // Q and K cut into blocks
      const cw = 12.5, ch = 12.5;
      const sub = c => `<tspan dy="3" style="font-size:.74em">${c}</tspan><tspan dy="-3"></tspan>`;
      [[`Q = X W${sub('Q')}`, 30], [`K = X W${sub('K')}`, 150]].forEach(([lab, y0]) => {
        p.push(`<text class="c11-svgt" x="8" y="${y0 - 8}">${lab} (6 × 12)</text>`);
        for (let i = 0; i < ST; i++) for (let j = 0; j < SD; j++) {
          const k = Math.floor(j / dk);
          p.push(`<g class="${PAL[k % PAL.length]}"><rect class="pf" x="${(8 + j * cw).toFixed(1)}" y="${(y0 + i * ch).toFixed(1)}" width="${(cw - 1.4).toFixed(1)}" height="${(ch - 1.4).toFixed(1)}" rx="1.5" style="stroke-width:.8"/></g>`);
        }
        p.push(`<text class="c11-svgt s" x="8" y="${y0 + ST * ch + 13}">${h} block${h > 1 ? 's' : ''} of ${dk} column${dk > 1 ? 's' : ''}</text>`);
      });
      // heat maps
      const cols = h <= 3 ? h : (h <= 6 ? 3 : 4), rows = Math.ceil(h / cols);
      const AW = 266, AH = 292, X0 = 200;
      const cell = Math.min((AW / cols - 12) / ST, (AH / rows - 20) / ST);
      As.forEach((A, k) => {
        const cx = X0 + (k % cols) * (AW / cols), cy = 4 + Math.floor(k / cols) * (AH / rows) + 14;
        p.push(`<text class="c11-svgt s" x="${cx}" y="${cy - 4}">head ${k + 1}</text>`);
        A.forEach((row, i) => row.forEach((a, j) => p.push(`<g class="${PAL[k % PAL.length]}"><rect x="${(cx + j * cell).toFixed(1)}" y="${(cy + i * cell).toFixed(1)}" width="${(cell - 0.8).toFixed(1)}" height="${(cell - 0.8).toFixed(1)}" style="fill:var(--pc);fill-opacity:${(0.05 + 0.95 * Math.min(1, a / 0.6)).toFixed(3)}"/></g>`)));
        if (k % cols === 0 && cell >= 9) SWORDS.forEach((w, i) => p.push(`<text class="c11-svgt s" x="${(cx - 3).toFixed(1)}" y="${(cy + i * cell + cell / 2 + 4).toFixed(1)}" text-anchor="end">${w}</text>`));
      });
      svg.innerHTML = p.join('');
      $('.m0').textContent = String(dk);
      $('.m1').textContent = '576 (+48)';
      $('.m2').textContent = `${h} × 36 = ${h * 36}`;
      $('.say').innerHTML = `h = ${h}: each head compares ${dk} of the 12 columns${h > 1 ? ' and finds its own pattern' : ''}. Still 4 × 12 × 12 = 576 weights, and the scores still take 6 × 6 × 12 = 432 multiply-adds. Only the stored attention weights grow: ${h} × 36.`;
    }
    hIn.addEventListener('input', draw);
    draw();
    return { redraw: draw };
  };
})();
