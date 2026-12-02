/* Chapter 13 simulations (section 13.4, retrieval-augmented generation).
   c13drag    one question followed through a RAG pipeline, step by step: embed, score, top k, prompt, answer
   c13dchunk  chunk size and overlap on a short document: where the cuts fall, and whether the answer stays whole
   c13dhybrid keyword (BM25), meaning (dense) and hybrid (reciprocal rank fusion) rankings side by side
   Contract: Widgets.NAME(el, ctx) -> { redraw(), onSlide?(), destroy?() }
   Pure logic lives in W.c13dlib so it can be tested with node; the Python at the end of Section 13.4
   uses the same corpus, tokenizer and formulas, so the numbers match. */
(function () {
  'use strict';
  const root = typeof window !== 'undefined' ? window : globalThis;
  const W = (root.Widgets = root.Widgets || {});

  /* ---------------- data: a made-up makerspace handbook ---------------- */
  // Dense "embeddings" are hand-made 8-number vectors, one number per topic:
  // [laser, printer, schedule, safety, materials, fault, training, electronics].
  // Real embedding models learn hundreds of dimensions from data; these only show the mechanics.
  const TOPICS = ['laser', 'printer', 'schedule', 'safety', 'materials', 'fault', 'training', 'electronics'];
  const DOCS = [
    { id: 'H1', t: 'Laser cutter bookings', x: 'Book the laser cutter on the reservation page in blocks of up to two hours per day. Bookings open seven days ahead, and a booking is released if you are 15 minutes late.', v: [0.7, 0, 0.9, 0, 0, 0, 0.2, 0] },
    { id: 'H2', t: 'Laser cutter materials', x: 'Never leave the laser cutter running unattended, and keep the laser cutter lid closed while cutting. PVC and vinyl are banned because they release chlorine gas when cut.', v: [0.8, 0, 0, 0.8, 0.6, 0, 0.2, 0] },
    { id: 'H3', t: '3D printer: first layer', x: 'If a print does not stick to the bed, clean the build plate with isopropyl alcohol, re-level the bed and print the first layer more slowly.', v: [0, 0.9, 0, 0, 0.2, 0.6, 0, 0] },
    { id: 'H4', t: '3D printer: error codes', x: 'Error E-217 means the nozzle temperature sensor is out of range. Switch the printer off, let it cool down and report it to staff. Do not try to repair it yourself.', v: [0, 0.7, 0, 0.3, 0, 0.9, 0, 0.1] },
    { id: 'H5', t: 'Filament', x: 'PLA filament is free for course projects. PETG and TPU filament can be bought at the front desk.', v: [0, 0.6, 0, 0, 0.9, 0, 0, 0] },
    { id: 'H6', t: 'Opening hours', x: 'The makerspace is open 9 am to 9 pm on weekdays and 10 am to 4 pm on Saturdays. It is closed on Sundays and university holidays.', v: [0, 0, 0.9, 0, 0, 0, 0.3, 0] },
    { id: 'H7', t: 'Training', x: 'Before you use any machine, complete the online safety module and a 30-minute hands-on session with a staff member.', v: [0.2, 0.2, 0.1, 0.8, 0, 0, 0.9, 0.2] },
    { id: 'H8', t: 'Soldering', x: 'Turn on the fume extractor before soldering and return the iron to its stand. Lead-free solder is provided at every bench.', v: [0, 0, 0, 0.7, 0.3, 0, 0.1, 0.9] }
  ];
  // Queries for the sparse / dense / hybrid comparison; rel = the chunk that answers it.
  const HQ = [
    { k: 'code', q: 'E-217', v: [0, 0.1, 0.2, 0.3, 0.1, 0.3, 0.4, 0.5], rel: 'H4', why: 'An exact code. BM25 finds the one chunk that contains it; an embedding model has never seen "E-217", so its vector says little.' },
    { k: 'para', q: "Why won't my model stay attached during printing?", v: [0, 0.9, 0, 0, 0.1, 0.5, 0, 0], rel: 'H3', why: 'A paraphrase. It shares no word with the answer ("printing" is not "print"), so BM25 finds nothing at all. The dense vector matches the meaning.' },
    { k: 'both', q: 'Can I cut vinyl on the laser?', v: [0.8, 0, 0, 0.4, 0.6, 0, 0, 0], rel: 'H2', why: 'Shared words and shared meaning: both retrievers agree, and fusion keeps the agreement.' },
    { k: 'syn', q: 'How long can I reserve the laser cutter?', v: [0.7, 0, 0.9, 0, 0, 0, 0, 0], rel: 'H1', why: '"Reserve" is not "reservation", so BM25 only sees "laser cutter" and ranks the safety chunk, which says it twice, first. Meaning puts the bookings chunk back on top.' }
  ];
  // Questions for the step-through. facts: what a grounded answer can say when that chunk is in the prompt.
  const SQ = [
    { q: 'How long can I book the laser cutter, and which materials are banned?', v: [0.8, 0, 0.6, 0.3, 0.5, 0, 0, 0],
      facts: [['H1', 'You can book it for up to two hours per day', 'The sources I was given do not say how long you can book it'],
              ['H2', 'PVC and vinyl are banned because they release chlorine gas', 'they do not say which materials are banned']] },
    { q: 'My 3D printer shows error E-217. What should I do?', v: [0, 0.8, 0, 0.1, 0, 0.9, 0, 0],
      facts: [['H4', 'E-217 means the nozzle temperature sensor is out of range: switch the printer off, let it cool and report it to staff', 'The sources I was given do not mention error E-217']] },
    { q: 'Is the makerspace open on Sundays?', v: [0, 0, 0.9, 0, 0, 0, 0.2, 0],
      facts: [['H6', 'No. It is closed on Sundays and university holidays', 'The sources I was given do not list the opening hours']] },
    { q: 'Can I bring my dog to the makerspace?', v: [0, 0, 0.3, 0.2, 0, 0, 0.3, 0],
      facts: [], none: 'The handbook sources I was given do not say whether dogs are allowed. Please ask the staff.' }
  ];
  // The document for the chunking explorer: eight sentences; sentence 5 (from 0) answers the question.
  const CDOC = [
    'The laser cutter is in room 114 and is open to members who have finished the safety training.',
    'Book it on the reservation page in blocks of up to two hours per day.',
    'Bookings open seven days ahead, and a booking is released if you are 15 minutes late.',
    'Never leave the machine running unattended, and keep the lid closed while it cuts.',
    'Turn on the air assist before every job.',
    'PVC and vinyl are banned because they release chlorine gas when cut.',
    'Acrylic, plywood up to 6 mm, cardboard and leather are allowed.',
    'If a fire starts, keep the lid closed, press the red stop button and call staff.'
  ];
  const CANS = 5, CQ = 'Which materials are banned?';

  /* ---------------- pure logic ---------------- */
  const STOP = new Set('a an the and or of to in on at is are it its be you your i my for if by with can do does what how which from before as'.split(' '));
  // Lower-case words; a hyphen or apostrophe inside a word keeps it whole (e-217, won't, re-level).
  function tokens(s) {
    const m = String(s).toLowerCase().replace(/’/g, "'").match(/[a-z0-9]+(?:['-][a-z0-9]+)*/g) || [];
    return m.filter(w => !STOP.has(w));
  }
  // BM25 with Lucene's idf, k1 = 1.2, b = 0.75. Each distinct query word counts once.
  // Returns [{i, s}] for the documents that share at least one word with the query, best first (ties: corpus order).
  function bm25(query, docs, k1 = 1.2, b = 0.75) {
    const D = docs.map(tokens), N = D.length, avg = D.reduce((s, d) => s + d.length, 0) / N;
    const q = [...new Set(tokens(query))], out = [];
    D.forEach((d, i) => {
      let s = 0, hit = false;
      q.forEach(w => {
        const tf = d.filter(x => x === w).length; if (!tf) return;
        const n = D.filter(x => x.includes(w)).length;
        const idf = Math.log(1 + (N - n + 0.5) / (n + 0.5));
        s += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * d.length / avg)); hit = true;
      });
      if (hit) out.push({ i, s });
    });
    return out.sort((p, r) => r.s - p.s || p.i - r.i);
  }
  function cosine(a, b) {
    let ab = 0, aa = 0, bb = 0;
    for (let j = 0; j < a.length; j++) { ab += a[j] * b[j]; aa += a[j] * a[j]; bb += b[j] * b[j]; }
    return aa && bb ? ab / Math.sqrt(aa * bb) : 0;
  }
  // Every document ranked by cosine similarity to the query vector, best first (ties: corpus order).
  function dense(qv, vecs) { return vecs.map((v, i) => ({ i, s: cosine(qv, v) })).sort((p, r) => r.s - p.s || p.i - r.i); }
  // Reciprocal rank fusion: score(d) = sum over lists of 1 / (k + rank), rank from 1. A document missing
  // from a list gets nothing from it. Ties: smaller index first.
  function rrf(lists, k = 60) {
    const sc = new Map();
    lists.forEach(L => L.forEach((d, r) => sc.set(d, (sc.get(d) || 0) + 1 / (k + r + 1))));
    return [...sc.entries()].map(([i, s]) => ({ i, s })).sort((p, r) => r.s - p.s || p.i - r.i);
  }
  // Retrieval metrics for one ranked list of ids and a set of relevant ids.
  const recallAt = (ranked, rel, k) => ranked.slice(0, k).filter(d => rel.includes(d)).length / rel.length;
  const precisionAt = (ranked, rel, k) => ranked.slice(0, k).filter(d => rel.includes(d)).length / k;
  const rr = (ranked, rel) => { const r = ranked.findIndex(d => rel.includes(d)); return r < 0 ? 0 : 1 / (r + 1); };
  // Chunking. words: the document's words with the sentence each belongs to.
  function words(sents) { const out = []; sents.forEach((s, j) => s.split(' ').forEach(w => out.push({ w, s: j }))); return out; }
  // Fixed size: windows of `size` words that start every size - overlap words. Returns [start, end) word ranges.
  function chunkFixed(n, size, overlap) {
    const step = Math.max(1, size - overlap), out = [];
    for (let a = 0; a < n; a += step) { out.push([a, Math.min(n, a + size)]); if (a + size >= n) break; }
    return out;
  }
  // Recursive: whole sentences packed up to `size` words; a longer sentence is cut into fixed windows.
  // Overlap repeats the trailing whole sentences of the previous chunk that fit in `overlap` words.
  function chunkSent(sents, size, overlap) {
    const lens = sents.map(s => s.split(' ').length), start = []; let acc = 0;
    lens.forEach(l => { start.push(acc); acc += l; });
    const out = []; let j = 0;
    while (j < sents.length) {
      if (lens[j] > size) {   // one sentence is too long: split it further, by words
        chunkFixed(lens[j], size, overlap).forEach(([a, b]) => out.push([start[j] + a, start[j] + b]));
        j++; continue;
      }
      let e = j, w = 0;
      while (e < sents.length && w + lens[e] <= size) { w += lens[e]; e++; }
      out.push([start[j], start[j] + w]);
      if (e >= sents.length) break;
      let back = e, ow = 0;   // carry whole sentences back for the overlap, but always move forward
      while (back - 1 > j && ow + lens[back - 1] <= overlap) { ow += lens[back - 1]; back--; }
      j = back;
    }
    return out;
  }
  // Grounded answer for a step-through question, given the chunk ids in the prompt (in order).
  function answer(sq, ids) {
    if (!sq.facts.length) return { text: sq.none, cites: [] };
    const have = [], miss = [], cites = [];
    sq.facts.forEach(([id, yes, no]) => { const p = ids.indexOf(id); if (p < 0) miss.push(no); else { have.push(yes + ' [' + (p + 1) + ']'); cites.push(p + 1); } });
    let text = have.join('. ');
    if (miss.length) { const m = miss.join('; '); text = text ? text + '. However, ' + m.charAt(0).toLowerCase() + m.slice(1) : m; }
    return { text: text + '.', cites };
  }
  // Where the answer sentence ends up: 'whole' if the top chunk holds all of it, 'split' if the top chunk
  // holds only part of it, 'missed' if the top chunk holds none of it.
  function chunkReport(sents, ansIdx, query, ranges) {
    const ws = words(sents), texts = ranges.map(([a, b]) => ws.slice(a, b).map(o => o.w).join(' '));
    const ai = ws.map((o, i) => o.s === ansIdx ? i : -1).filter(i => i >= 0), a0 = ai[0], a1 = ai[ai.length - 1] + 1;
    const hits = bm25(query, texts), top = hits.length ? hits[0].i : -1;
    let state = 'missed';
    if (top >= 0) { const [a, b] = ranges[top]; state = a <= a0 && b >= a1 ? 'whole' : (b > a0 && a < a1 ? 'split' : 'missed'); }
    const stored = ranges.reduce((s, [a, b]) => s + b - a, 0);
    const wholeRank = hits.findIndex(h => ranges[h.i][0] <= a0 && ranges[h.i][1] >= a1) + 1;   // 0: no chunk holds it whole
    return { top, state, stored, total: ws.length, n: ranges.length, wholeRank };
  }
  W.c13dlib = { TOPICS, DOCS, HQ, SQ, CDOC, CANS, CQ, tokens, bm25, cosine, dense, rrf, recallAt, precisionAt, rr, words, chunkFixed, chunkSent, answer, chunkReport };
  if (typeof document === 'undefined') return;

  /* ---------------- shared DOM helpers ---------------- */
  let uid = 0;
  const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const G = () => root.GD;
  const reduced = () => (G() && G().reducedMotion) ? G().reducedMotion() : false;
  const PAL = ['p-blue', 'p-gold', 'p-teal', 'p-rose', 'p-purple', 'p-green', 'p-orange'];

  if (!document.getElementById('c13d-style')) {
    const st = document.createElement('style'); st.id = 'c13d-style';
    st.textContent = `
.c13d-wrap { padding: .8em .9em; display: grid; gap: .6em; }
.c13d-row { display: flex; flex-wrap: wrap; gap: .45em .9em; align-items: center; font: 600 .82em var(--ui); }
.c13d-seg { display: inline-flex; flex-wrap: wrap; border: 1px solid var(--line); border-radius: 8px; overflow: hidden; }
.c13d-seg button { font: 600 .92em var(--ui); padding: .38em .7em; border: 0; border-right: 1px solid var(--line); background: var(--surface); color: var(--ink); cursor: pointer; }
.c13d-seg button:last-child { border-right: 0; }
.c13d-seg button.on { background: var(--p-blue); color: var(--surface); }
.c13d-ctl { display: inline-grid; grid-template-columns: auto 9em auto; gap: .5em; align-items: center; }
.c13d-ctl output { font: 600 1em var(--mono); color: var(--p-blue); min-width: 2.2em; }
.c13d-q { font: 400 .9em/1.4 var(--ui); background: var(--p-blue-soft); border: 1px solid color-mix(in srgb, var(--p-blue) 35%, transparent); border-radius: 10px; padding: .4em .7em; color: var(--ink); min-height: 2.8em; height: 2.8em; overflow: hidden; display: flex; align-items: center; }
.c13d-q b { color: var(--p-blue); font-weight: 700; margin-right: .4em; }
/* step-through */
.c13d-steps { display: flex; flex-wrap: wrap; gap: .3em; }
.c13d-steps span { font: 700 .72em var(--ui); letter-spacing: .03em; padding: .3em .65em; border-radius: 999px; border: 1.5px solid var(--line); color: var(--ink-2); background: var(--surface); }
.c13d-steps span.done { border-color: var(--p-blue); color: var(--p-blue); }
.c13d-steps span.on { background: var(--p-blue); border-color: var(--p-blue); color: var(--surface); }
.c13d-stage { display: grid; grid-template-rows: minmax(0, 1fr); height: 15.5em; overflow: hidden; border: 1px solid var(--line); border-radius: 8px; padding: .55em .7em; background: var(--sunk); }
.c13d-stage > div { grid-area: 1 / 1; visibility: hidden; min-width: 0; min-height: 0; overflow: auto; }
.c13d-stage > div.on { visibility: visible; }
.c13d-cap { font: 400 .84em/1.45 var(--ui); color: var(--ink); margin: 0 0 .45em; }
.c13d-cap b { color: var(--p-blue); }
.c13d-vec { display: grid; grid-template-columns: repeat(8, minmax(0, 1fr)); gap: .35em; align-items: end; height: 7.5em; margin-top: .3em; }
.c13d-vec div { display: grid; grid-template-rows: 1fr auto auto; height: 100%; text-align: center; font: 600 .66em var(--ui); color: var(--ink-2); }
.c13d-vec i { align-self: end; display: block; background: var(--pc); border-radius: 4px 4px 0 0; min-height: 2px; }
.c13d-vec b { font: 600 1.05em var(--mono); color: var(--ink); }
.c13d-list { display: grid; gap: .22em; font: 400 .8em/1.25 var(--ui); }
.c13d-li { display: grid; grid-template-columns: 2.4em minmax(0, 1fr) 7em 3.2em; gap: .5em; align-items: center; padding: .18em .4em; border-radius: 6px; transition: opacity .25s; }
.c13d-li .id { font: 700 .95em var(--mono); color: var(--pc); }
.c13d-li .bar { height: .7em; background: var(--surface); border-radius: 4px; overflow: hidden; border: 1px solid var(--line); }
.c13d-li .bar i { display: block; height: 100%; background: var(--pc); }
.c13d-li .v { font: 600 .95em var(--mono); text-align: right; color: var(--ink); }
.c13d-li.keep { background: var(--ps); box-shadow: inset 4px 0 0 var(--pc); }
.c13d-li.drop { opacity: .38; }
.c13d-cut { border-top: 2px dashed var(--p-rose); margin: .1em 0; position: relative; }
.c13d-cut span { position: absolute; right: 0; top: -.75em; font: 700 .7em var(--ui); color: var(--p-rose); background: var(--sunk); padding: 0 .3em; }
.c13d-prompt { font: 400 .78em/1.45 var(--ui); background: var(--surface); border: 1px solid var(--line); border-radius: 8px; padding: .45em .65em; display: grid; gap: .3em; }
.c13d-prompt .part { background: var(--ps); border-left: 3px solid var(--pc); padding: .12em .45em; border-radius: 3px; }
.c13d-prompt .part i { font: 700 .78em var(--ui); font-style: normal; color: var(--pc); text-transform: uppercase; letter-spacing: .05em; margin-right: .35em; }
.c13d-ans { font: 400 .9em/1.5 var(--ui); background: var(--p-green-soft); border: 1px solid color-mix(in srgb, var(--p-green) 50%, transparent); border-radius: 14px; border-bottom-left-radius: 4px; padding: .55em .8em; color: var(--ink); max-width: 40em; }
.c13d-ans.miss { background: var(--p-gold-soft); border-color: color-mix(in srgb, var(--p-gold) 55%, transparent); }
.c13d-ans sup, .c13d-src b { font: 700 .8em var(--mono); color: var(--p-green); }
.c13d-src { font: 400 .78em/1.5 var(--ui); color: var(--ink-2); margin-top: .5em; }
/* chunking */
.c13d-doc { font: 400 .86em/1.95 var(--read); color: var(--ink); background: var(--surface); border: 1px solid var(--line); border-radius: 8px; padding: .5em .7em; height: 11.8em; overflow: auto; }
.c13d-doc span { padding: .12em .1em; border-radius: 3px; background: var(--ps); }
.c13d-doc span.ov { background: linear-gradient(180deg, var(--ps) 50%, var(--ps2) 50%); }
.c13d-doc span.ans { text-decoration: underline 2.5px var(--p-rose); text-underline-offset: 3px; }
.c13d-doc span.top { box-shadow: 0 0 0 1.5px var(--ink); }
.c13d-doc span.cs { box-shadow: inset 3px 0 0 var(--pc); }
.c13d-doc span.cs.top { box-shadow: inset 3px 0 0 var(--pc), 0 0 0 1.5px var(--ink); }
.c13d-msg { font: 400 .84em/1.45 var(--ui); background: var(--sunk); border-radius: 8px; padding: .45em .7em; height: 4.6em; overflow: auto; color: var(--ink); }
.c13d-msg b.ok { color: var(--good); } .c13d-msg b.bad { color: var(--p-rose); } .c13d-msg b.mid { color: var(--warn); }
.c13d-key { display: flex; flex-wrap: wrap; gap: .3em 1.1em; font: 600 .74em var(--ui); color: var(--ink-2); }
.c13d-key u { text-decoration: underline 2.5px var(--p-rose); text-underline-offset: 3px; color: var(--ink); }
.c13d-key s { text-decoration: none; box-shadow: 0 0 0 1.5px var(--ink); border-radius: 3px; padding: 0 .3em; color: var(--ink); }
/* ranking comparison */
.c13d-cols { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: .6em; }
@container (max-width: 560px) { .c13d-cols { grid-template-columns: minmax(0, 1fr); } }
@media (max-width: 560px) { .c13d-cols { grid-template-columns: minmax(0, 1fr); } }
.c13d-col { border: 1px solid color-mix(in srgb, var(--pc) 40%, transparent); border-top: 4px solid var(--pc); border-radius: 8px; background: var(--surface); padding: .35em .45em .45em; min-width: 0; }
.c13d-col h4 { margin: 0 0 .3em; font: 700 .8em var(--ui); color: var(--pc); display: flex; justify-content: space-between; gap: .4em; }
.c13d-col h4 span { font-weight: 500; color: var(--ink-2); }
.c13d-rk { display: grid; grid-template-columns: 1.3em minmax(0, 1fr) 3.4em; gap: .35em; align-items: center; font: 400 .76em/1.3 var(--ui); padding: .2em .3em; border-radius: 5px; min-height: 1.75em; color: var(--ink); }
.c13d-rk .n { font: 700 1em var(--mono); color: var(--ink-2); }
.c13d-rk .t { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.c13d-rk .t b { font: 700 .95em var(--mono); color: var(--pc); margin-right: .3em; }
.c13d-rk .s { font: 600 .95em var(--mono); text-align: right; }
.c13d-rk.rel { background: var(--p-green-soft); box-shadow: inset 0 0 0 1.5px var(--p-green); }
.c13d-rk.empty { color: var(--ink-2); font-style: italic; }
html.slides .c13d-stage { height: 14em; }
html.slides .c13d-doc { height: 10.6em; }`;
    document.head.appendChild(st);
  }
  function slider(label, min, max, step, val) {
    const id = 'c13d-' + (++uid);
    return { id, html: `<span class="c13d-ctl"><label for="${id}">${label}</label><input type="range" id="${id}" min="${min}" max="${max}" step="${step}" value="${val}"><output for="${id}">${val}</output></span>` };
  }

  /* ====================================================================
     c13drag: one question through the pipeline, step by step
     ==================================================================== */
  W.c13drag = function (el) {
    const L = W.c13dlib, V = DOCS.map(d => d.v);
    const QL = ['Booking and materials', 'Error E-217', 'Open on Sundays?', 'Bring a dog?'];
    const STEPS = ['1 Embed', '2 Score', '3 Keep top k', '4 Build prompt', '5 Answer'];
    const ks = slider('Chunks kept, k', 1, 4, 1, 2);
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'One question through the pipeline')}</b><span class="mini">a made-up makerspace handbook, eight chunks</span></div>
      <div class="c13d-wrap">
        <div class="c13d-row"><span class="c13d-seg" role="group" aria-label="Question">${QL.map((t, i) => `<button type="button" data-q="${i}">${esc(t)}</button>`).join('')}</span>${ks.html}</div>
        <div class="c13d-q" aria-live="polite"></div>
        <div class="c13d-steps">${STEPS.map((s, i) => `<span data-s="${i}">${s}</span>`).join('')}</div>
        <div class="c13d-stage">${STEPS.map((s, i) => `<div data-p="${i}"></div>`).join('')}</div>
        <div class="btns"><button class="btn" data-a="back">Back</button><button class="btn" data-a="next">Next</button><button class="btn primary" data-a="play">Play</button></div>
      </div>`;
    const $ = s => el.querySelector(s), kin = el.querySelector('#' + ks.id), kout = kin.nextElementSibling;
    const panes = [...el.querySelectorAll('.c13d-stage > div')], pills = [...el.querySelectorAll('.c13d-steps span')];
    let qi = 0, step = 0, timer = 0;
    function render() {
      const sq = SQ[qi], k = +kin.value, ranked = L.dense(sq.v, V), kept = ranked.slice(0, k).map(o => DOCS[o.i].id);
      kout.textContent = k;
      el.querySelectorAll('[data-q]').forEach(b => b.classList.toggle('on', +b.dataset.q === qi));
      $('.c13d-q').innerHTML = `<b>Question</b>${esc(sq.q)}`;
      const mx = Math.max(...sq.v);
      panes[0].innerHTML = `<p class="c13d-cap"><b>Embed.</b> The question becomes a vector: one number per topic, from the same embedding model that embedded the chunks. (Here eight hand-made numbers; real models use hundreds, learned from data.)</p>
        <div class="c13d-vec">${sq.v.map((x, j) => `<div class="${PAL[j % PAL.length]}"><i style="height:${Math.max(2, 100 * x / mx)}%"></i><b>${x.toFixed(1)}</b><span>${TOPICS[j]}</span></div>`).join('')}</div>`;
      const list = mode => `<div class="c13d-list">${ranked.map((o, r) => {
        const d = DOCS[o.i], cls = mode ? (r < k ? 'keep' : 'drop') : '';
        return (mode && r === k ? `<div class="c13d-cut"><span>top ${k} above this line</span></div>` : '') +
          `<div class="c13d-li ${PAL[o.i % PAL.length]} ${cls}"><span class="id">${d.id}</span><span>${esc(d.t)}</span><span class="bar"><i style="width:${Math.max(0, o.s) * 100}%"></i></span><span class="v">${o.s.toFixed(2)}</span></div>`;
      }).join('')}</div>`;
      panes[1].innerHTML = `<p class="c13d-cap"><b>Score.</b> Cosine similarity between the question vector and every chunk vector, best first.</p>${list(false)}`;
      panes[2].innerHTML = `<p class="c13d-cap"><b>Keep the top ${k}.</b> Only these chunks go to the model. Everything below the line is invisible to it.</p>${list(true)}`;
      panes[3].innerHTML = `<p class="c13d-cap"><b>Augment.</b> The kept chunks are pasted into the prompt, numbered so the answer can cite them.</p>
        <div class="c13d-prompt"><div class="part p-slate"><i>instructions</i>Answer only from the sources below and cite them as [n]. If they do not contain the answer, say so.</div>
        ${kept.map((id, j) => { const d = DOCS.find(x => x.id === id); return `<div class="part ${PAL[DOCS.indexOf(d) % PAL.length]}"><i>source [${j + 1}] ${d.id}</i>${esc(d.x)}</div>`; }).join('')}
        <div class="part p-blue"><i>question</i>${esc(sq.q)}</div></div>`;
      const a = L.answer(sq, kept), miss = !a.cites.length || sq.facts.length > a.cites.length;
      panes[4].innerHTML = `<p class="c13d-cap"><b>Generate.</b> The model writes an answer grounded in the sources, with citations you can check.</p>
        <div class="c13d-ans${miss ? ' miss' : ''}">${esc(a.text).replace(/\[(\d)\]/g, '<sup>[$1]</sup>')}</div>
        <div class="c13d-src">${kept.map((id, j) => `<b>[${j + 1}]</b> ${id} ${esc(DOCS.find(x => x.id === id).t)}`).join(' &nbsp; ')}</div>
        <p class="c13d-cap" style="margin-top:.6em;color:var(--ink-2)">The answer text is scripted to show what a grounded model does with exactly these sources.</p>`;
      panes.forEach((p, i) => p.classList.toggle('on', i === step));
      pills.forEach((p, i) => { p.classList.toggle('on', i === step); p.classList.toggle('done', i < step); });
      $('[data-a=back]').disabled = step === 0; $('[data-a=next]').disabled = step === STEPS.length - 1;
    }
    function stop() { clearInterval(timer); timer = 0; $('[data-a=play]').textContent = 'Play'; }
    function play() {
      if (timer) { stop(); return; }
      if (reduced()) { step = STEPS.length - 1; render(); return; }
      if (step >= STEPS.length - 1) step = 0; else step++;
      render(); $('[data-a=play]').textContent = 'Pause';
      timer = setInterval(() => { if (!el.offsetParent || step >= STEPS.length - 1) { stop(); return; } step++; render(); if (step >= STEPS.length - 1) stop(); }, 1800);
    }
    el.querySelectorAll('[data-q]').forEach(b => b.onclick = () => { qi = +b.dataset.q; render(); });
    kin.oninput = render;
    $('[data-a=back]').onclick = () => { stop(); step = Math.max(0, step - 1); render(); };
    $('[data-a=next]').onclick = () => { stop(); step = Math.min(STEPS.length - 1, step + 1); render(); };
    $('[data-a=play]').onclick = play;
    render();
    return { redraw() {}, onSlide() {}, destroy() { stop(); } };
  };

  /* ====================================================================
     c13dchunk: chunk size and overlap
     ==================================================================== */
  W.c13dchunk = function (el) {
    const L = W.c13dlib, WS = L.words(CDOC);
    const sz = slider('Chunk size (words)', 8, 60, 2, 18), ov = slider('Overlap (words)', 0, 20, 1, 0);
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Chunk size and overlap')}</b><span class="mini">question: “${esc(CQ)}”</span></div>
      <div class="c13d-wrap">
        <div class="c13d-row"><span class="c13d-seg" role="group" aria-label="Splitter"><button type="button" data-m="fixed">Fixed size</button><button type="button" data-m="rec">Recursive (sentences first)</button></span>${sz.html}${ov.html}</div>
        <div class="c13d-doc" aria-live="polite"></div>
        <div class="c13d-key"><span>colors: one per chunk; two-tone words are in two chunks (overlap)</span><span><u>answer sentence</u></span><span><s>chunk BM25 retrieves first</s></span></div>
        <div class="metrics"><div><span>Chunks</span><b data-o="n"></b></div><div><span>Words stored</span><b data-o="st"></b></div><div><span>Answer in top chunk</span><b data-o="ans"></b></div></div>
        <div class="c13d-msg"></div>
      </div>`;
    const $ = s => el.querySelector(s), si = el.querySelector('#' + sz.id), oi = el.querySelector('#' + ov.id);
    let mode = 'fixed';
    function render() {
      const size = +si.value; if (+oi.value >= size) oi.value = size - 2;
      const over = +oi.value;
      si.nextElementSibling.textContent = size; oi.nextElementSibling.textContent = over;
      el.querySelectorAll('[data-m]').forEach(b => b.classList.toggle('on', b.dataset.m === mode));
      const R = mode === 'fixed' ? L.chunkFixed(WS.length, size, over) : L.chunkSent(CDOC, size, over);
      const rep = L.chunkReport(CDOC, CANS, CQ, R);
      const owner = WS.map(() => []);
      R.forEach(([a, b], c) => { for (let i = a; i < b; i++) owner[i].push(c); });
      $('.c13d-doc').innerHTML = WS.map((o, i) => {
        const cs = owner[i], c0 = cs[0], c1 = cs[cs.length - 1];
        const st = `--pc:var(--${PAL[c0 % 4]});--ps:var(--${PAL[c0 % 4]}-soft);--ps2:var(--${PAL[c1 % 4]}-soft)`;
        const cls = [cs.length > 1 ? 'ov' : '', o.s === CANS ? 'ans' : '', cs.includes(rep.top) ? 'top' : '', R.some(([a]) => a === i) ? 'cs' : ''].join(' ');
        return `<span class="${cls}" style="${st}">${esc(o.w)}</span>`;
      }).join(' ');
      $('[data-o=n]').textContent = rep.n;
      $('[data-o=st]').textContent = `${rep.stored} (${(rep.stored / rep.total).toFixed(2)}×)`;
      const lab = { whole: 'whole', split: 'cut in two', missed: 'missing' }[rep.state];
      $('[data-o=ans]').textContent = lab;
      const msg = {
        whole: `<b class="ok">Whole.</b> The chunk retrieved first holds the entire answer sentence, so the model can answer from it.`,
        split: `<b class="mid">Cut in two.</b> The chunk retrieved first holds only part of the answer sentence. The model sees "${esc(WS.slice(R[rep.top][0], R[rep.top][1]).filter(o => o.s === CANS).map(o => o.w).join(' '))}" and may answer half the question.${rep.wholeRank ? ` The overlap kept a whole copy in another chunk, retrieved at rank ${rep.wholeRank}.` : ''}`,
        missed: `<b class="bad">Missed.</b> The chunk retrieved first does not contain the answer sentence.`
      }[rep.state];
      $('.c13d-msg').innerHTML = msg + (size >= 44 ? ' Large chunks also bring in text the question did not ask about.' : '');
    }
    el.querySelectorAll('[data-m]').forEach(b => b.onclick = () => { mode = b.dataset.m; render(); });
    si.oninput = render; oi.oninput = render;
    render();
    return { redraw() {}, onSlide() {}, destroy() {} };
  };

  /* ====================================================================
     c13dhybrid: sparse, dense and hybrid rankings
     ==================================================================== */
  W.c13dhybrid = function (el) {
    const L = W.c13dlib, X = DOCS.map(d => d.x), V = DOCS.map(d => d.v), ROWS = 5;
    const QL = ['E-217', "won't stay attached", 'vinyl on the laser', 'reserve the cutter'];
    const kk = slider('Fusion constant k', 1, 100, 1, 60);
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Keywords, meaning, or both')}</b><span class="mini">same eight handbook chunks</span></div>
      <div class="c13d-wrap">
        <div class="c13d-row"><span class="c13d-seg" role="group" aria-label="Query">${QL.map((t, i) => `<button type="button" data-q="${i}">${esc(t)}</button>`).join('')}</span>${kk.html}</div>
        <div class="c13d-q" aria-live="polite"></div>
        <div class="c13d-cols"><div class="c13d-col p-orange" data-c="0"></div><div class="c13d-col p-teal" data-c="1"></div><div class="c13d-col p-purple" data-c="2"></div></div>
        <div class="c13d-msg"></div>
      </div>`;
    const $ = s => el.querySelector(s), ki = el.querySelector('#' + kk.id);
    let qi = 0;
    function col(c, title, sub, list, fmt, rel) {
      const rows = [];
      for (let r = 0; r < ROWS; r++) {
        const o = list[r];
        if (!o) { rows.push(`<div class="c13d-rk empty"><span class="n">${r + 1}</span><span class="t">${r === 0 ? 'no chunk shares a word' : '–'}</span><span class="s"></span></div>`); continue; }
        const d = DOCS[o.i];
        rows.push(`<div class="c13d-rk${d.id === rel ? ' rel' : ''}"><span class="n">${r + 1}</span><span class="t"><b>${d.id}</b>${esc(d.t)}</span><span class="s">${fmt(o.s)}</span></div>`);
      }
      $(`[data-c="${c}"]`).innerHTML = `<h4>${title}<span>${sub}</span></h4>${rows.join('')}`;
    }
    function render() {
      const h = HQ[qi], k = +ki.value; ki.nextElementSibling.textContent = k;
      el.querySelectorAll('[data-q]').forEach(b => b.classList.toggle('on', +b.dataset.q === qi));
      $('.c13d-q').innerHTML = `<b>Query</b>${esc(h.q)}`;
      const b = L.bm25(h.q, X), d = L.dense(h.v, V), f = L.rrf([b.map(o => o.i), d.map(o => o.i)], k);
      col(0, 'Keywords', 'BM25', b, s => s.toFixed(2), h.rel);
      col(1, 'Meaning', 'dense cosine', d, s => s.toFixed(2), h.rel);
      col(2, 'Hybrid', 'rank fusion', f, s => s.toFixed(4), h.rel);
      const rk = list => { const r = list.findIndex(o => DOCS[o.i].id === h.rel); return r < 0 ? 'not found' : 'rank ' + (r + 1); };
      $('.c13d-msg').innerHTML = `Answer chunk <b>${h.rel}</b>: keywords ${rk(b)}, meaning ${rk(d)}, hybrid ${rk(f)}. ${esc(h.why)}`;
    }
    el.querySelectorAll('[data-q]').forEach(bt => bt.onclick = () => { qi = +bt.dataset.q; render(); });
    ki.oninput = render;
    render();
    return { redraw() {}, onSlide() {}, destroy() {} };
  };
})();
