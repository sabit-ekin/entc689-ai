/* Tokens and decoding lab (#play-language): one text feeds three linked parts.
   (a) Tokenizer: byte-pair encoding (BPE) learned merge by merge, with the pair table, the vocabulary, the text
       re-tokenized live and a chart of token counts; your own sentence encoded with the learned merges.
   (b) Language model: an n-gram model over characters or BPE tokens, its held-out perplexity, a surprisal map of
       the held-out text and the next-token distribution for any context.
   (c) Decoding: two settings side by side from the same prompt and the same random numbers; click a token to see
       the distribution after each transform and the uniform number that picked it.
   Modes (tab bar above the lab, link parameter mx; Classic = the three parts above):
     Detective   the decoding step of one generated token as a block diagram (context → n-gram model → penalty →
                 ÷T and softmax → top-k → top-p → min-p → renormalize → inverse CDF with u → token), with a table of
                 the top tokens at every stage and the kept tokens laid end to end (their q add up to 1);
     Storyteller the same diagram lit one stage at a time while the text is written token by token;
     Guess first the student picks the next token from five candidates before the diagram is shown; a score is kept.
   No panel scrolls inside: long texts are paged (‹ ›) and long tables show what fits with "+ n more".
   Every number comes from the objects in language-algo.js (tested in tools/play_tests/test_language.py). */
(function () {
  'use strict';
  const M = window.PGM, A = window.PGA.language, T = PG.tex, F = PG.fmt, esc = PG.esc;
  const vis = s => String(s).replace(/ /g, '\u2581');   // a visible space marker for labels
  const PARTS = [['tok', 'Tokenizer'], ['lm', 'Language model'], ['dec', 'Decoding']];
  const METH = { greedy: 'Greedy', beam: 'Beam search', sample: 'Sampling' };
  const DEF = { A: { m: 'greedy', b: 3, t: 1, k: 0, p: 1, mp: 0, r: 1 }, B: { m: 'sample', b: 3, t: 0.8, k: 0, p: 0.9, mp: 0, r: 1 } };
  const RANGE = { b: [1, 8], t: [0.1, 5], k: [0, 40], p: [0.05, 1], mp: [0, 0.5], r: [1, 3] };
  const BINS = [1, 2, 4, 6, 8];   // surprisal bins in bits: h0 < 1 ≤ h1 < 2 ≤ h2 < 4 ≤ h3 < 6 ≤ h4 < 8 ≤ h5
  const bin = b => { let i = 0; while (i < BINS.length && b >= BINS[i]) i++; return i; };
  const MIXES = [
    ['classic', 'Classic', 'The lab as it was: the tokenizer, the language model and decoding, with the Inspector'],
    ['detective', 'Detective', 'Why this token? The decoding step as a block diagram, with the real numbers for the top tokens'],
    ['story', 'Storyteller', 'Write the text one token at a time and watch each stage of the decoding step light up'],
    ['guess', 'Guess first', 'Pick the next token from five candidates before the model shows its choice, and keep score']
  ];
  // the stages of one decoding step (box ids of the diagram), in order; greedy uses only four of them
  const SEQ_S = ['ctx', 'model', 'pen', 'temp', 'topk', 'topp', 'minp', 'renorm', 'sample', 'token'];
  const SEQ_G = ['ctx', 'model', 'pen', 'token'];
  const STAGE = { ctx: 'Context', model: 'Model', pen: 'Repetition penalty', temp: 'Temperature', topk: 'Top-k', topp: 'Top-p', minp: 'Min-p', renorm: 'Renormalize', sample: 'Inverse CDF', token: 'Next token' };
  const KROWS = 8, NOPT = 5;   // rows of the step table; choices in Guess first

  function injectStyle() {
    if (document.getElementById('language-style')) return;
    const s = document.createElement('style'); s.id = 'language-style';
    const soft = ['blue', 'teal', 'orange', 'purple', 'gold', 'green', 'rose'];
    s.textContent = `
.pg-stage.lg-tok{grid-template-columns:minmax(0,1.55fr) minmax(0,1fr);grid-template-rows:minmax(0,1fr) minmax(0,.8fr) 4.4em;grid-template-areas:"text pairs" "chart vocab" "own own"}
.pg-stage.lg-lm{grid-template-columns:minmax(0,1.15fr) minmax(0,1fr);grid-template-rows:minmax(0,.95fr) minmax(0,1fr);grid-template-areas:"held held" "bars curve"}
.pg-stage.lg-dec{grid-template-columns:minmax(0,1fr) minmax(0,1fr);grid-template-rows:minmax(0,.8fr) minmax(0,1.2fr);grid-template-areas:"a b" "view view"}
.lg-pn{position:relative;min-width:0;min-height:0;display:flex;flex-direction:column;background:var(--surface);border:1px solid var(--line);border-radius:8px;overflow:hidden}
.lg-pn.lg-ab{border-left:4px solid var(--abc)}
.lg-pn.lg-ab .lg-ph{align-items:center;justify-content:flex-start;color:color-mix(in srgb,var(--abc) 75%,var(--ink))}
.lg-pn.lg-ab .lg-ph .pg-abb{width:1.6em;height:1.6em;font-size:.95em;flex:none}
.lg-pn.lg-ab .lg-pi{margin-left:auto}
.lg-ph{display:flex;justify-content:space-between;gap:.6em;align-items:baseline;padding:.32em .6em;border-bottom:1px solid var(--line);font:700 .72em var(--ui);letter-spacing:.03em;color:var(--ink-2);white-space:nowrap;overflow:hidden}
.lg-ph .lg-pi{font-weight:600;overflow:hidden;text-overflow:ellipsis}
.lg-ph .lg-pt{min-width:0;overflow:hidden;text-overflow:ellipsis}
.lg-pb{flex:1;min-height:0;overflow:hidden;position:relative;padding:.45em .6em}
.lg-txt{font:500 .84em/1.9 var(--mono);white-space:pre-wrap;word-break:break-word;color:var(--ink)}
.lg-clip{overflow:hidden}.lg-clip>.lg-txt{position:relative}
.lg-nav{display:inline-flex;gap:.25em;align-items:center;flex:none;font-weight:600}
.lg-nav button{font:700 1.05em/1.2 var(--ui);border:1px solid var(--line);background:var(--surface);color:var(--ink);border-radius:4px;padding:0 .5em;cursor:pointer}
.lg-nav button:disabled{opacity:.35;cursor:default}
.lg-more td,.lg-chip.lg-more,p.lg-more{color:var(--ink-2);font-style:italic;font-weight:600}
.lg-vbh{font:600 .78em var(--ui);color:var(--ink-2);margin:0 0 .2em}
.lg-vb.lg-vb2{margin:0 0 .45em;max-height:2.8em;overflow:hidden;align-content:flex-start}
.lg-q{display:inline-block;min-width:1.4em;text-align:center;border-radius:3px;background:var(--p-blue-soft);color:var(--p-blue);font-weight:700}
.pg-stage.lg-mx{grid-template-columns:minmax(0,1fr);grid-template-rows:8.8em auto;grid-template-areas:"txt" "diag";align-content:start}
.lg-mx .pg-dpanel{grid-area:diag}
.lg-btns{display:flex;flex-wrap:nowrap;gap:.35em;overflow:hidden;margin:.1em 0 .25em}
.lg-btns .btn{padding:.45em .8em;font-size:.88em;white-space:nowrap}
.lg-st{font:600 .82em var(--ui);color:var(--ink-2);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;margin:0 0 .3em}
.lg-vd{height:5.4em;overflow:hidden;box-sizing:border-box}
.lg-ptbl{table-layout:fixed;margin-top:.2em}
.lg-ptbl th,.lg-ptbl td{overflow:hidden;text-overflow:ellipsis}
.lg-ptbl th:first-child{width:34%}
.lg-ptbl tr.pk td{background:var(--p-gold-soft);font-weight:700}
.lg-ptbl tr.sum td{border-top:2px solid var(--line);font-weight:700}
.lg-ptbl td.off{color:var(--ink-2)}
.lg-ptbl .lg-chip{max-width:7.5em;overflow:hidden;text-overflow:ellipsis;vertical-align:middle}
.lg-t{border-radius:3px;padding:.1em 0;cursor:pointer;box-shadow:inset -1px 0 0 var(--surface)}
${soft.map((c, i) => `.lg-t.c${i},.lg-chip.c${i}{background:var(--p-${c}-soft)}`).join('')}
.lg-t.nw{box-shadow:inset 0 -3px 0 var(--p-gold),inset -1px 0 0 var(--surface)}
.lg-t.hl{outline:2px solid var(--p-purple);outline-offset:-1px;position:relative;z-index:1}
.lg-t.sel{outline:2.5px solid var(--ink);outline-offset:-1px;position:relative;z-index:2}
.lg-t.cx{box-shadow:inset 0 -3px 0 var(--p-teal)}
.lg-t.h0{background:transparent}.lg-t.h1{background:color-mix(in srgb,var(--p-rose) 12%,transparent)}.lg-t.h2{background:color-mix(in srgb,var(--p-rose) 25%,transparent)}
.lg-t.h3{background:color-mix(in srgb,var(--p-rose) 40%,transparent)}.lg-t.h4{background:color-mix(in srgb,var(--p-rose) 58%,transparent)}.lg-t.h5{background:color-mix(in srgb,var(--p-rose) 78%,transparent)}
.lg-pr{color:var(--ink-2);font-style:italic}
.lg-chip{display:inline-block;font:600 .92em/1.35 var(--mono);padding:0 .3em;border-radius:4px;background:var(--sunk);color:var(--ink);white-space:pre}
.lg-tbl{width:100%;border-collapse:collapse;font:500 .8em var(--ui)}
.lg-tbl th{font-weight:700;color:var(--ink-2);text-align:left;padding:.2em .35em;border-bottom:1px solid var(--line)}
.lg-tbl td{padding:.22em .35em;border-bottom:1px solid var(--line);white-space:nowrap}
.lg-tbl td.n{font-family:var(--mono);text-align:right}
.lg-tbl tr[data-a],.lg-tbl tr[data-m]{cursor:pointer}
.lg-tbl tr.top td{background:var(--p-gold-soft);font-weight:700}
.lg-tbl tr.on td{outline:1px solid var(--p-purple)}
.lg-tbl i.bar{display:inline-block;height:.55em;background:var(--p-blue);border-radius:2px;margin-right:.35em;vertical-align:middle;opacity:.75}
.lg-vb{display:flex;flex-wrap:wrap;gap:.25em;margin-top:.4em}
.lg-own{display:flex;flex-wrap:wrap;gap:.22em;align-items:center;cursor:pointer}
.lg-own .lg-chip{position:relative}
.lg-in input,.lg-in textarea{width:100%;box-sizing:border-box;font:500 .9em var(--mono);padding:.35em .45em;border:1px solid var(--line);border-radius:6px;background:var(--surface);color:var(--ink);margin-top:.2em}
.lg-in textarea{height:7.5em;resize:vertical;font-size:.8em}
.lg-msg{color:var(--warn)}
.lg-ib .pg-ieq{font-size:.92em}
.lg-ib table{margin:.3em 0 .6em}
.lg-leg{display:inline-flex;gap:.15em;align-items:center}
.lg-leg i{display:inline-block;width:1.1em;height:.75em;border-radius:2px}
@media (max-width:760px){
.pg-stage.lg-tok{grid-template-columns:minmax(0,1fr);grid-template-rows:19em 15em 14em 13em 7em;grid-template-areas:"text" "pairs" "chart" "vocab" "own"}
.pg-stage.lg-lm{grid-template-columns:minmax(0,1fr);grid-template-rows:17em 15em 13em;grid-template-areas:"held" "bars" "curve"}
.pg-stage.lg-dec{grid-template-columns:minmax(0,1fr);grid-template-rows:11em 11em 20em;grid-template-areas:"a" "b" "view"}
.pg-stage.lg-tok .pg-cv,.pg-stage.lg-lm .pg-cv,.pg-stage.lg-dec .pg-cv{min-height:0}
.pg-stage.lg-mx{grid-template-rows:9.6em auto}
.lg-ptbl{font-size:.74em}
.lg-vd{height:7.6em}
}`;
    document.head.appendChild(s);
  }

  PG.register('language', function (body, api) {
    injectStyle();
    const P = api.params;
    const num = (v, d, lo, hi) => { const x = +v; return v == null || v === '' || !isFinite(x) ? d : Math.max(lo, Math.min(hi, x)); };
    const readSide = s => { const o = {}, pre = s.toLowerCase(); for (const key of Object.keys(DEF[s])) { const v = P[pre + key]; o[key] = key === 'm' ? (METH[v] ? v : DEF[s].m) : num(v, DEF[s][key], RANGE[key][0], RANGE[key][1]); } o.b = Math.round(o.b); o.k = Math.round(o.k); return o; };
    const st = {
      part: PARTS.some(p => p[0] === P.part) ? P.part : 'tok',
      corpus: A.CORPORA.some(c => c.id === P.c) ? P.c : 'alice',
      j: P.j != null && P.j !== '' ? Math.round(num(P.j, 100, 0, 400)) : null,
      sent: typeof P.s === 'string' ? P.s.slice(0, 160) : 'The White Rabbit hurried down the rabbit-hole.',
      unit: P.u === 'bpe' ? 'bpe' : 'char', n: Math.round(num(P.n, 4, 1, 4)), sm: P.sm === 'addk' ? 'addk' : 'abs', k: num(P.k, 0.1, 0.001, 5), d: num(P.d, 0.75, 0.05, 0.95),
      prompt: typeof P.p === 'string' ? P.p.slice(0, 120) : null, len: Math.round(num(P.len, 60, 5, 120)), seed: Math.round(num(P.seed, 1, 1, 999999)),
      dec: { A: readSide('A'), B: readSide('B') }, edit: P.e === 'B' ? 'B' : 'A',
      own: '', lmPos: null, sel: { s: 'B', t: 0 }, shown: null,
      // the explain mode; in a mode the stage shows the edited setting's step st.sel.t, the Storyteller's stage
      // index rs (−1: not started), the guess (a token id, null: not guessed yet) and the score [right, tries]
      mx: MIXES.some(x => x[0] === P.mx) ? P.mx : 'classic', part0: null, rs: -1, guess: null, score: [0, 0]
    };
    if (st.mx !== 'classic') { st.part0 = st.part; st.part = 'dec'; st.sel = { s: st.edit, t: 0 }; }
    let bpe = null, textVer = 0, gen = null;
    const csCache = new Map(), lmCache = new Map(), evCache = new Map();
    const cap = (m, n) => { while (m.size > n) m.delete(m.keys().next().value); };
    const corpusInfo = () => A.CORPORA.find(c => c.id === st.corpus);
    const corpusText = () => (st.corpus === 'own' ? st.own : corpusInfo().text);
    const defPrompt = () => (st.corpus === 'own' ? '' : corpusInfo().prompt);

    /* ---------- layout ---------- */
    const L = PG.layout(body);
    // no scrolling inside: Classic keeps the stage at a fixed height in view; the modes grow with the diagram panel
    const grow = PG.grow(body, { stick: st.mx === 'classic' });
    const modeBar = PG.modes(body, MIXES, st.mx, v => setMix(v));
    const mixOn = () => st.mx !== 'classic';
    L.stage.classList.add('lg-stage');
    const gPart = PG.ui.group(L.rail, 'Part', { lead: true });
    // opening (c) shows the prompt alone: Write and Next token then have something to do (Codex review, Dec 2026)
    const segPart = PG.ui.seg(gPart, { value: st.part, options: PARTS, onChange: v => { st.part = v; insp.pin(null); stopAll(); if (v === 'dec') { st.shown = 0; st.sel.t = 0; } buildStage(); syncRail(); save(); draw(); insp.refresh(); } });
    PG.ui.note(gPart, 'The three parts share one text: (a) learns merges from all of it; (b) learns the same kind of merges again from its training part only, so the held-out test stays unseen; the model of (b) writes in (c).');

    const gText = PG.ui.group(L.rail, 'Text');
    const selText = PG.ui.select(gText, { label: 'Corpus', value: st.corpus, options: A.CORPORA.map(c => [c.id, c.title]).concat([['own', 'Your own text (paste it below)']]), onChange: v => {
      if (v === 'own') { ownBox.hidden = false; if (!st.own) { ownMsg.textContent = 'Paste at least a few sentences, then press Train.'; return; } }
      else ownBox.hidden = true;
      st.corpus = v; st.prompt = null; promptIn.input.value = defPrompt(); retrain(); afterText();
    } });
    const ownBox = PG.el(gText, 'div', 'ctl lg-in'); ownBox.hidden = st.corpus !== 'own';
    const ownId = PG.id('lgown');
    ownBox.innerHTML = `<label for="${ownId}">Your text (up to ${A.MAX_TEXT} characters; it stays in this page, not in the link)</label><textarea id="${ownId}" spellcheck="false"></textarea>`;
    const ownArea = ownBox.querySelector('textarea');
    PG.ui.buttons(ownBox, [{ label: 'Train on this text', primary: true, onClick: () => {
      const s = A.normalize(ownArea.value), nch = A.chunks(s).length;
      if (s.length < 150 || nch < 30) { ownMsg.textContent = `Too short: ${s.length} characters and ${nch} words after cleaning. Paste at least about 150 characters (30 words) so a part can be held out.`; return; }
      st.own = ownArea.value.slice(0, A.MAX_TEXT * 2); st.corpus = 'own'; selText.set('own', true); st.prompt = ''; promptIn.input.value = ''; ownMsg.textContent = ''; retrain(); afterText();
    } }, { label: 'Open a .txt file', title: 'Read a plain-text file from your computer into the box. It stays in this page: nothing is uploaded.', onClick: () => fileIn.click() }]);
    const ownMsg = PG.ui.note(ownBox, '', 'lg-msg');
    // your own text from a file: picked or dropped on the box, read in the browser
    const fileIn = PG.el(ownBox, 'input'); fileIn.type = 'file'; fileIn.accept = '.txt,.md,text/plain'; fileIn.hidden = true;
    function readText(f) {
      if (!f) return;
      if (f.size > 2e6) { ownMsg.textContent = `${f.name} is too big: use a plain-text file under 2 MB.`; return; }
      f.text().then(t => { ownArea.value = t.slice(0, A.MAX_TEXT * 2); ownMsg.textContent = `Read ${f.name} (${t.length} characters; the lab uses the first ${A.MAX_TEXT} after cleaning). Press Train on this text.`; })
        .catch(() => { ownMsg.textContent = `Could not read ${f.name} as text.`; });
    }
    fileIn.addEventListener('change', () => { readText(fileIn.files && fileIn.files[0]); fileIn.value = ''; });
    ownArea.addEventListener('dragover', e => e.preventDefault());
    ownArea.addEventListener('drop', e => { const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]; if (f) { e.preventDefault(); readText(f); } });
    const srcNote = PG.ui.note(gText, '');

    // (a) tokenizer controls
    const gTok = PG.ui.group(L.rail, 'Run · byte-pair encoding', { run: true });
    const sJ = PG.ui.slider(gTok, { label: 'Merges learned', min: 0, max: 400, step: 1, value: 0, onInput: v => setJ(v) });
    const runTok = PG.runner(gTok, {
      stepLabel: 'Merge', speeds: [['Slow', 0.12], ['Medium', 0.4], ['Fast', 2]], speed: 1,
      step: () => { if (st.j >= bpe.merges.length) return false; setJ(st.j + 1, true); return st.j < bpe.merges.length; },
      reset: () => setJ(0, true), toEnd: () => setJ(bpe.merges.length, true), draw: () => { sJ.set(st.j, true); if (st.part === 'tok') renderStage(); save(); insp.refresh(); },
      visible: () => st.part === 'tok' && !!L.stage.offsetParent
    });
    const sentIn = textInput(gTok, 'Tokenize your own sentence', st.sent, 160, v => { st.sent = v; soon(() => { renderOwn(); save(); insp.refresh(); }); });
    const tokNote = PG.ui.note(gTok, '');

    // (b) model controls, shared with (c)
    const gLM = PG.ui.group(L.rail, 'N-gram model');
    const segUnit = PG.ui.seg(gLM, { label: 'Tokens', value: st.unit, options: [['char', 'Characters'], ['bpe', 'BPE tokens', 'BPE as in part (a), but learned from the training part of the text only']], onChange: v => { st.unit = v; changedModel(); } });
    const sN = PG.ui.slider(gLM, { label: 'Order n (context = n − 1 tokens)', min: 1, max: 4, step: 1, value: st.n, onInput: v => { st.n = v; changedModel(); } });
    const segSm = PG.ui.seg(gLM, { label: 'Smoothing', value: st.sm, options: [['addk', 'Add-k'], ['abs', 'Discounting', 'Interpolated absolute discounting: subtract d from every seen count and give that mass to the shorter context']], onChange: v => { st.sm = v; syncRail(); changedModel(); } });
    const sK = PG.ui.slider(gLM, { label: 'k (added to every count)', min: -60, max: 14, step: 1, value: st.k, map: v => +Math.pow(10, v / 20).toPrecision(2), unmap: v => Math.round(Math.log10(v) * 20), fmt: v => String(v), onInput: v => { st.k = v; changedModel(true); } });
    const sD = PG.ui.slider(gLM, { label: 'd (discount per seen count)', min: 0.05, max: 0.95, step: 0.05, value: st.d, fmt: v => v.toFixed(2), onInput: v => { st.d = v; changedModel(true); } });
    const lmNote = PG.ui.note(gLM, '');

    // (c) decoding controls
    const gDec = PG.ui.group(L.rail, 'Run · decoding', { run: true });
    const promptIn = textInput(gDec, 'Prompt', st.prompt == null ? '' : st.prompt, 120, v => { st.prompt = v; soon(() => { changedDec(); }); });
    const sLen = PG.ui.slider(gDec, { label: 'Tokens to generate', min: 5, max: 120, step: 1, value: st.len, onInput: v => { st.len = v; changedDec(true); } });
    PG.ui.buttons(gDec, [{ label: 'New random draws', title: 'A new fixed sequence of uniform numbers, shared by both settings', onClick: () => { st.seed++; changedDec(); } }]);
    const segEdit = PG.ui.seg(gDec, { label: 'The controls below change', value: st.edit, options: [['A', 'Setting A'], ['B', 'Setting B']], onChange: v => {
      st.edit = v; syncDec();
      if (mixOn()) { resetPlay(); insp.pin(null); renderMix(); insp.refresh(); }
      save();
    } });
    // the edited setting's own controls sit in its A or B card (A blue, B purple, as on the stage's two panels)
    const abCol = s => (s === 'B' ? 'purple' : 'blue');
    const gSet = PG.ui.group(gDec, 'Setting A', { ab: 'A', color: 'blue' });
    const segMeth = PG.ui.seg(gSet, { label: 'Method', value: st.dec[st.edit].m, options: [['greedy', 'Greedy'], ['beam', 'Beam'], ['sample', 'Sample']], onChange: v => { cur().m = v; syncDec(); changedDec(); } });
    const sB = PG.ui.slider(gSet, { label: 'Beam width', min: 1, max: 8, step: 1, value: 3, onInput: v => { cur().b = v; changedDec(true); } });
    const sT = PG.ui.slider(gSet, { label: 'Temperature T', min: -40, max: 28, step: 1, value: 1, map: v => +Math.pow(10, v / 40).toPrecision(2), unmap: v => Math.round(Math.log10(v) * 40), fmt: v => String(v), onInput: v => { cur().t = v; changedDec(true); } });
    const sTK = PG.ui.slider(gSet, { label: 'Top-k (0 = off)', min: 0, max: 40, step: 1, value: 0, fmt: v => (v ? String(v) : 'off'), onInput: v => { cur().k = v; changedDec(true); } });
    const sTP = PG.ui.slider(gSet, { label: 'Top-p (1 = off)', min: 0.05, max: 1, step: 0.05, value: 1, fmt: v => (v < 1 ? v.toFixed(2) : 'off'), onInput: v => { cur().p = v; changedDec(true); } });
    const sMP = PG.ui.slider(gSet, { label: 'Min-p (0 = off)', min: 0, max: 0.5, step: 0.01, value: 0, fmt: v => (v ? v.toFixed(2) : 'off'), onInput: v => { cur().mp = v; changedDec(true); } });
    const sR = PG.ui.slider(gSet, { label: 'Repetition penalty θ (1 = off)', min: 1, max: 3, step: 0.05, value: 1, fmt: v => (v > 1 ? v.toFixed(2) : 'off'), onInput: v => { cur().r = v; changedDec(true); } });
    const decNote = PG.ui.note(gSet, '');
    const runDec = PG.runner(gDec, {
      playLabel: 'Write', stepLabel: 'Next token', speeds: [['Slow', 0.07], ['Fast', 0.25]],
      step: () => { if (st.shown >= st.len) st.shown = 0; st.shown++; st.sel.t = st.shown - 1; return st.shown < st.len; },   // at the end: write again from the prompt
      reset: () => { st.shown = 0; st.sel.t = 0; }, toEnd: () => { st.shown = st.len; },
      draw: () => { renderDecText(); drawView(); insp.refresh(); },
      visible: () => st.part === 'dec' && !!L.stage.offsetParent
    });
    const metLM = PG.ui.metrics(L.rail, ['Held-out perplexity', 'Bits per character', 'Training perplexity']);
    const metTok = PG.ui.metrics(L.rail, ['Tokens', 'Vocabulary', 'Characters per token']);
    const metDec = PG.ui.metrics(L.rail, ['A: bits per token', 'B: bits per token', 'A and B agree for']);
    const cur = () => st.dec[st.edit];

    function textInput(parent, label, value, max, onInput) {
      const id = PG.id('lgin'), box = PG.el(parent, 'div', 'ctl lg-in');
      box.innerHTML = `<label for="${id}">${label}</label><input id="${id}" type="text" maxlength="${max}" spellcheck="false" autocomplete="off">`;
      const input = box.querySelector('input'); input.value = value;
      input.addEventListener('input', () => onInput(input.value));
      return { el: box, input };
    }
    let soonT = 0;
    const soon = f => { clearTimeout(soonT); soonT = setTimeout(f, 160); };
    let rafT = 0;
    const later = f => { cancelAnimationFrame(rafT); rafT = requestAnimationFrame(f); };

    function syncRail() {
      const mx = mixOn();   // the modes are about decoding: st.part is 'dec' there
      gPart.hidden = mx; runDec.el.hidden = mx; lmNote.hidden = st.part === 'dec';   // perplexity notes belong to part (b)
      gTok.hidden = st.part !== 'tok'; gLM.hidden = st.part === 'tok'; gDec.hidden = st.part !== 'dec';
      metTok.el.hidden = st.part !== 'tok'; metLM.el.hidden = st.part !== 'lm'; metDec.el.hidden = mx || st.part !== 'dec';
      sK.el.hidden = st.sm !== 'addk'; sD.el.hidden = st.sm !== 'abs';
      syncDec();
    }
    function syncDec() {
      const o = cur();
      PG.ui.abHead(gSet, st.edit, 'Setting ' + st.edit, abCol(st.edit));
      segMeth.set(o.m, true); sB.set(o.b, true); sT.set(o.t, true); sTK.set(o.k, true); sTP.set(o.p, true); sMP.set(o.mp, true); sR.set(o.r, true);
      sB.el.hidden = o.m !== 'beam';
      [sT, sTK, sTP, sMP].forEach(s => (s.el.hidden = o.m !== 'sample'));
      sR.el.hidden = o.m === 'beam';
      decNote.textContent = methodNote();
    }
    function methodNote() {
      const o = cur();
      return o.m === 'greedy' ? 'Greedy takes the most likely token at every step (after the repetition penalty). Temperature and the filters do not matter.'
        : o.m === 'beam' ? 'Beam search keeps the best few partial texts by their total log probability, then returns the best one. It uses no random numbers.'
          : 'Sampling draws each token with the uniform number of its step, after the penalty, the temperature and the filters.';
    }
    function save() {
      const o = { part: mixOn() ? st.part0 || 'dec' : st.part, c: st.corpus === 'own' ? '' : st.corpus, j: st.j, s: st.sent, u: st.unit, n: st.n, sm: st.sm, len: st.len, seed: st.seed, e: st.edit };
      if (mixOn()) o.mx = st.mx;
      if (st.sm === 'addk') o.k = st.k; else o.d = st.d;
      if (st.prompt != null && st.prompt !== defPrompt()) o.p = st.prompt;
      for (const s of ['A', 'B']) for (const [key, v] of Object.entries(st.dec[s])) if (v !== DEF[s][key]) o[s.toLowerCase() + key] = v;
      api.save(o);
    }

    /* ---------- text, BPE and the model (cached, rebuilt lazily) ---------- */
    function retrain() {
      bpe = A.trainBPE(corpusText(), { maxMerges: 400 });
      textVer++;
      const Mx = bpe.merges.length;
      if (st.j == null || st.j > Mx) st.j = Math.min(Mx, 100);
      sJ.input.max = Mx; sJ.set(st.j, true);
      csCache.clear(); lmCache.clear(); evCache.clear(); gen = null; st.lmPos = null;
      const info = st.corpus === 'own' ? 'Your own text.' : corpusInfo().source;
      srcNote.innerHTML = `${esc(info)} After cleaning (lowercase, letters, digits, basic punctuation, single spaces): ${bpe.nChars} characters, ${bpe.nChunks} words and marks.`;
    }
    function afterText() { insp.pin(null); stopAll(); st.shown = st.len; buildStage(); syncRail(); save(); draw(); insp.refresh(); }
    const lmJ = () => (st.unit === 'char' ? 0 : st.j);
    function getCS(j) { let c = csCache.get(j); if (!c) { c = A.corpusSeq(bpe, j); csCache.set(j, c); cap(csCache, 16); } return c; }
    // a token of the language model (parts b and c) as text: its tokenizer is fitted on the training chunks only
    const ltok = t => getCS(lmJ()).tok(t);
    function getLM(j, n) { const key = j + '|' + n; let m = lmCache.get(key); if (!m) { const cs = getCS(j); m = A.ngram(cs.seq, n, cs.V, cs.split); lmCache.set(key, m); cap(lmCache, 24); } return m; }
    const smObj = () => (st.sm === 'addk' ? { type: 'addk', k: st.k } : { type: 'abs', d: st.d });
    const smKey = () => (st.sm === 'addk' ? 'k' + st.k : 'd' + st.d);
    function getEval(j, n) {
      const key = j + '|' + n + '|' + smKey(); let e = evCache.get(key);
      if (!e) {
        const cs = getCS(j), lm = getLM(j, n), sm = smObj();
        e = { held: A.perplexity(lm, cs.seq, cs.split, cs.seq.length, sm), train: A.perplexity(lm, cs.seq, 0, cs.split, sm) };
        e.bpc = cs.heldChars ? e.held.bits / cs.heldChars : NaN;
        evCache.set(key, e); cap(evCache, 48);
      }
      return e;
    }
    function promptIds() {
      const raw = st.prompt == null ? defPrompt() : st.prompt, cs = getCS(lmJ()), e = A.encode(cs.tk, raw, cs.J);
      const ids = e.ids.filter(t => t >= 0), trail = /\s$/.test(raw), sp = cs.tk.base.indexOf(' ');
      if (trail && st.unit === 'char' && sp >= 0 && e.normalized.length) ids.push(sp);
      return { ids, unknown: e.unknown, dropped: trail && st.unit === 'bpe' && e.normalized.length > 0, raw };
    }
    function getGen() {
      const key = [textVer, lmJ(), st.unit, st.n, smKey(), st.prompt, st.len, st.seed, JSON.stringify(st.dec)].join('|');
      if (gen && gen.key === key) return gen;
      const j = lmJ(), lm = getLM(j, st.n), sm = smObj(), pr = promptIds(), U = A.uniforms(st.seed, st.len);
      const run = s => {
        const o = st.dec[s];
        if (o.m === 'beam') { const b = A.beam(lm, sm, pr.ids, o.b, st.len); const lp = b.path.map((k, t) => b.levels[t].kept[k].lp); return { m: 'beam', ids: b.ids, beam: b, bits: lp.map(v => -v / Math.LN2) }; }
        const g = A.generate(lm, sm, pr.ids, { method: o.m, T: o.t, topk: o.k, topp: o.p, minp: o.mp, rep: o.r }, U, st.len);
        return { m: o.m, ids: g.ids, steps: g.steps, bits: g.steps.map(x => x.bitsRaw) };
      };
      gen = { key, pr, U, lm, A: run('A'), B: run('B') };
      if (st.shown == null || st.shown > st.len) st.shown = st.len;
      if (st.sel.t >= st.len) st.sel.t = st.len - 1;
      return gen;
    }
    function changedModel(drag) {
      gen = null; st.lmPos = null; if (!drag) insp.pin(null); stopAll(); st.shown = st.len;
      if (st.part === 'lm' || st.part === 'dec') { renderStage(); }
      save(); insp.refresh();
    }
    function changedDec(drag) {
      if (!drag) insp.pin(null); runDec.stop(); stopStory(); st.shown = st.len;
      later(() => { renderStage(); save(); insp.refresh(); });
    }
    function setJ(j, quiet) {
      j = Math.max(0, Math.min(bpe.merges.length, Math.round(j)));
      if (j === st.j && !quiet) return;
      st.j = j; if (!quiet) sJ.set(j, true);
      if (st.unit === 'bpe') { gen = null; st.lmPos = null; }
      if (quiet) return;   // the runner repaints once per frame
      if (st.part === 'tok') renderStage();
      save(); insp.refresh();
    }
    function stopAll() { runTok.stop(); runDec.stop(); stopStory(); }

    /* ---------- stage ---------- */
    let V = {};   // the current part's panels and canvases
    // a panel; o.paged: its text is shown one page at a time (‹ › in the header) instead of scrolling
    // an A or B output panel: the slot's colored edge and round badge, as on the rail's Setting card
    function abPanel(pn, s) {
      pn.el.classList.add('lg-ab'); pn.el.style.setProperty('--abc', `var(--p-${abCol(s)})`);
      let b = pn.el.querySelector('.lg-ph > .pg-abb'); if (!b) { b = document.createElement('span'); b.className = 'pg-abb'; b.setAttribute('aria-hidden', 'true'); pn.title.before(b); }
      b.textContent = s;
    }
    function panel(area, title, o) {
      const el = PG.el(L.stage, 'div', 'lg-pn'); el.style.gridArea = area;
      el.innerHTML = `<div class="lg-ph"><span class="lg-pt">${title}</span><span class="lg-pi"></span></div><div class="lg-pb"></div>`;
      const pn = { el, title: el.querySelector('.lg-pt'), info: el.querySelector('.lg-pi'), body: el.querySelector('.lg-pb'), pg: 0 };
      if (o && o.paged) {
        const nav = PG.el(el.querySelector('.lg-ph'), 'span', 'lg-nav'); nav.hidden = true;
        nav.innerHTML = '<button type="button" data-d="-1" aria-label="Previous page of the text">‹</button><span></span><button type="button" data-d="1" aria-label="Next page of the text">›</button>';
        pn.nav = nav; pn.navTxt = nav.querySelector('span'); pn.navB = nav.querySelectorAll('button');
        nav.addEventListener('click', e => { const b = e.target.closest('button'); if (b && !b.disabled) { pn.pg += +b.dataset.d; fitPage(pn); } });
      }
      return pn;
    }
    // shows the page of a paged panel (body = .lg-clip > .lg-txt) that holds focus (or page pn.pg): whole lines only,
    // moved with a transform, so the panel keeps its height and never scrolls
    function fitPage(pn, focus) {
      if (!pn || !pn.nav) return;
      const clip = pn.body.firstElementChild, txt = clip && clip.classList.contains('lg-clip') ? clip.firstElementChild : null;
      const cs = getComputedStyle(pn.body), H = pn.body.clientHeight - parseFloat(cs.paddingTop) - parseFloat(cs.paddingBottom);
      if (!txt || !(H > 0)) { pn.nav.hidden = true; return; }
      const tc = getComputedStyle(txt);
      let lh = parseFloat(tc.lineHeight); if (!(lh > 0)) lh = parseFloat(tc.fontSize) * 1.9;
      const per = Math.max(1, Math.floor((H + 0.5) / lh)), ph = per * lh;
      clip.style.height = ph + 'px';
      const pages = Math.max(1, Math.ceil((txt.scrollHeight - 1) / ph));
      if (focus) pn.pg = Math.floor((focus.offsetTop + 1) / ph);
      pn.pg = Math.max(0, Math.min(pages - 1, pn.pg));
      txt.style.transform = pn.pg ? `translateY(${(-pn.pg * ph).toFixed(2)}px)` : '';
      pn.nav.hidden = pages < 2; pn.navTxt.textContent = `${pn.pg + 1} / ${pages}`;
      pn.navB[0].disabled = pn.pg === 0; pn.navB[1].disabled = pn.pg >= pages - 1;
    }
    // removes the items (from the end) that would overflow box, and shows how many with more(n) (it adds or updates
    // a marker); measured, so the panel never scrolls whatever its size
    function clipItems(box, items, more) {
      if (!items.length || !box.clientHeight) return;
      const fits = () => box.scrollHeight <= box.clientHeight + 1;
      if (fits()) return;
      const bottom = box.getBoundingClientRect().bottom - parseFloat(getComputedStyle(box).paddingBottom) + 0.5;
      let n = items.length;
      while (n > 1 && items[n - 1].getBoundingClientRect().bottom > bottom) n--;
      for (let i = n; i < items.length; i++) items[i].remove();
      more(items.length - n);
      while (n > 1 && !fits()) { items[--n].remove(); more(items.length - n); }
    }
    function moreRow(anyRow, cols, text) {
      const tb = anyRow.parentNode; let tr = tb.querySelector('tr.lg-more');
      if (!tr) { tr = document.createElement('tr'); tr.className = 'lg-more'; tr.innerHTML = `<td colspan="${cols}"></td>`; tb.appendChild(tr); }
      tr.firstChild.textContent = text;
    }
    function moreChip(box, text) {
      let c = box.querySelector('.lg-chip.lg-more');
      if (!c) c = PG.el(box, 'span', 'lg-chip lg-more');
      c.textContent = text;
    }
    function cvs(area, label, caption) { const c = PG.canvas(L.stage, { label, caption }); c.wrap.style.gridArea = area; return c; }
    const offs = [];
    function buildStage() {
      offs.splice(0).forEach(f => f());
      L.stage.innerHTML = ''; L.stage.className = 'pg-stage lg-stage lg-' + (mixOn() ? 'mx' : st.part); V = { part: mixOn() ? 'mix' : st.part };
      if (mixOn()) {
        // the edited setting's text (paged, fixed height) and the panel with the decoding step
        V.txt = panel('txt', 'Setting', { paged: true });
        V.diag = PG.dpanel(L.stage, {
          onBox: id => {
            if (hiddenAns() || !SEQ_S.includes(id)) return;
            if (st.mx === 'story') { stopStory(); const m = mixStep(); if (m.s) { const k = m.seq.indexOf(id); if (k >= 0) st.rs = k; } }
            insp.toggle({ kind: 'box', id }); renderMix();
          },
          onHover: id => { if (!hiddenAns()) insp.hover(id && SEQ_S.includes(id) ? { kind: 'box', id } : null); }
        });
        V.diag.addEventListener('click', onMixClick);
        V.txt.body.addEventListener('click', e => {
          const el = e.target.closest('.lg-t[data-t]'); if (!el || st.mx === 'guess') return;
          const m = mixStep(); if (!m.s) return;
          stopStory(); st.sel.t = +el.dataset.t; if (st.mx === 'story') st.rs = m.seq.length - 1;
          renderMix(); insp.refresh();
        });
        renderStage();
        return;
      }
      if (st.part === 'tok') {
        V.text = panel('text', 'The text, cut into tokens', { paged: true });
        V.pairs = panel('pairs', 'Most frequent adjacent pairs');
        V.chart = cvs('chart', 'Chart of the number of tokens in the text as merges are learned, for characters, words and BPE', '');
        V.vocab = panel('vocab', 'Vocabulary');
        V.own = panel('own', 'Your sentence');
        tokenEvents(V.text.body, '.lg-t', el => ({ kind: 'tok', id: +el.dataset.t }));
        rowEvents(V.pairs.body, 'tr[data-a]', el => ({ kind: 'pair', id: el.dataset.a + ',' + el.dataset.b, a: +el.dataset.a, b: +el.dataset.b }));
        rowEvents(V.vocab.body, '[data-m]', el => ({ kind: 'merge', id: +el.dataset.m }));
        V.own.body.addEventListener('click', () => { insp.toggle({ kind: 'own', id: 'own' }); });
        V.own.body.addEventListener('pointerenter', () => insp.hover({ kind: 'own', id: 'own' }));
        V.own.body.addEventListener('pointerleave', () => insp.hover(null));
        offs.push(PG.pointer(V.chart.el, {
          hover: p => { const j = chartJ(p); if (j != null) { insp.hover({ kind: 'chart', id: j }); drawChart(); } },
          leave: () => { insp.hover(null); drawChart(); },
          click: p => { const j = chartJ(p); if (j != null) { stopAll(); setJ(j); } }
        }));
        V.chart.el.addEventListener('keydown', e => { const d = e.key === 'ArrowRight' ? 1 : e.key === 'ArrowLeft' ? -1 : 0; if (d) { e.preventDefault(); stopAll(); setJ(st.j + d * (e.shiftKey ? 10 : 1)); } });
      } else if (st.part === 'lm') {
        V.held = panel('held', 'Held-out text, colored by surprisal', { paged: true });
        V.bars = cvs('bars', 'Bar chart of the next-token distribution after the selected context', '');
        V.curve = cvs('curve', 'Perplexity on the training and held-out text for n = 1 to 4', '');
        tokenEvents(V.held.body, '.lg-t', el => ({ kind: 'ho', id: +el.dataset.i }), sel => { st.lmPos = sel.id; drawBars(); markContext(); }, () => { drawBars(); markContext(); });
        offs.push(PG.pointer(V.bars.el, {
          hover: p => { const w = barHit(p); insp.hover(w == null ? null : { kind: 'cand', id: w }); drawBars(); },
          leave: () => { insp.hover(null); drawBars(); },
          click: p => { const w = barHit(p); if (w != null) { insp.toggle({ kind: 'cand', id: w }); drawBars(); } }
        }));
        V.bars.el.addEventListener('keydown', e => { const d = e.key === 'ArrowRight' ? 1 : e.key === 'ArrowLeft' ? -1 : 0; if (d) { e.preventDefault(); const cs = getCS(lmJ()); st.lmPos = Math.max(cs.split, Math.min(cs.seq.length - 1, lmPos() + d)); insp.pin({ kind: 'ho', id: st.lmPos }); renderHeld(); drawBars(); } });
        offs.push(PG.pointer(V.curve.el, {
          hover: p => { const n = curveHit(p); insp.hover(n == null ? null : { kind: 'pp', id: n }); drawCurve(); },
          leave: () => { insp.hover(null); drawCurve(); },
          click: p => { const n = curveHit(p); if (n != null) { st.n = n; sN.set(n, true); changedModel(); insp.pin({ kind: 'pp', id: n }); } }
        }));
      } else {
        V.a = panel('a', 'Setting A', { paged: true }); V.b = panel('b', 'Setting B', { paged: true });
        V.view = cvs('view', 'The selected step: the distribution after each transform and the uniform number that picked the token, or the beam search tree', '');
        for (const [pn, s] of [[V.a, 'A'], [V.b, 'B']]) tokenEvents(pn.body, '.lg-t[data-t]', el => ({ kind: 'gtok', id: s + ':' + el.dataset.t, s, t: +el.dataset.t }), sel => { st.sel = { s: sel.s, t: sel.t }; renderDecText(); drawView(); }, () => drawView());
        V.view.el.addEventListener('keydown', e => { const d = e.key === 'ArrowRight' ? 1 : e.key === 'ArrowLeft' ? -1 : 0; if (d) { e.preventDefault(); st.sel.t = Math.max(0, Math.min(st.shown - 1, st.sel.t + d)); insp.pin({ kind: 'gtok', id: st.sel.s + ':' + st.sel.t, s: st.sel.s, t: st.sel.t }); renderDecText(); drawView(); } });
      }
      renderStage();
    }
    // one delegated listener per token container: hover previews, click pins
    function tokenEvents(box, sel, toSel, onPin, onHover) {
      let last = null;
      box.addEventListener('pointerover', e => { const el = e.target.closest(sel); if (!el || !box.contains(el)) return; const s = toSel(el); if (last && last.kind === s.kind && last.id === s.id) return; last = s; insp.hover(s); applyHL(); onHover && onHover(); });
      box.addEventListener('pointerleave', () => { last = null; insp.hover(null); applyHL(); onHover && onHover(); });
      box.addEventListener('click', e => { const el = e.target.closest(sel); if (!el || !box.contains(el)) return; const s = toSel(el); insp.toggle(s); if (onPin && insp.pinned) onPin(s); applyHL(); });
    }
    function rowEvents(box, sel, toSel) {
      box.addEventListener('pointerover', e => { const el = e.target.closest(sel); if (el) { insp.hover(toSel(el)); applyHL(); } });
      box.addEventListener('pointerleave', () => { insp.hover(null); applyHL(); });
      box.addEventListener('click', e => { const el = e.target.closest(sel); if (el) { insp.toggle(toSel(el)); applyHL(); } });
    }
    function renderStage() {
      if (!bpe) return;
      if (V.part === 'mix') { renderMix(); return; }
      if (V.part === 'tok') { renderTokText(); renderPairs(); renderVocab(); renderOwn(); drawChart(); metricsTok(); }
      else if (V.part === 'lm') { renderHeld(); drawBars(); drawCurve(); metricsLM(); }
      else if (V.part === 'dec') { getGen(); renderDecText(); drawView(); metricsDec(); }
    }
    function draw() { if (V.part === 'tok') drawChart(); else if (V.part === 'lm') { drawBars(); drawCurve(); } else if (V.part === 'dec') drawView(); }

    /* ---------- (a) tokenizer views ---------- */
    let tokKey = '';
    function renderTokText() {
      const key = st.j + '|' + textVer;
      if (tokKey === key && V.text.body.firstChild) { applyHL(); return; }
      tokKey = key;
      const nw = st.j > 0 ? bpe.merges[st.j - 1].id : -1, out = [];
      for (const i of bpe.order) { const q = bpe.segAt(i, st.j); q.forEach((t, r) => out.push(`<span class="lg-t c${t % 7}${t === nw ? ' nw' : ''}${r ? '' : ' cs'}" data-t="${t}" title="id ${t}">${esc(bpe.tok(t))}</span>`)); }
      V.text.body.innerHTML = `<div class="lg-clip"><div class="lg-txt">${out.join('')}</div></div>`;
      fitPage(V.text);   // the characters do not move as merges are learned, so the page stays put
      V.text.info.textContent = `${bpe.tokensAt[st.j]} tokens after ${st.j} merge${st.j === 1 ? '' : 's'}` + (nw >= 0 ? ` · newest: ${vis(bpe.vocab[nw])}` : '');
      applyHL();
    }
    const chip = (t, extra) => `<span class="lg-chip c${(t >= 0 ? t : 0) % 7}"${extra || ''}>${esc(vis(bpe.tok(t)))}</span>`;
    // the same chip for the ids of the language model, which uses the tokenizer fitted on the training text only
    const chipL = (t, extra) => `<span class="lg-chip c${(t >= 0 ? t : 0) % 7}"${extra || ''}>${esc(vis(ltok(t)))}</span>`;
    function renderPairs() {
      const tab = bpe.pairsAt(st.j), done = st.j >= bpe.merges.length, mx = tab.length ? tab[0].n : 1;
      V.pairs.info.textContent = done ? (tab.length && tab[0].n >= 2 ? 'stopped at the merge limit' : 'no pair occurs twice: training stopped') : `merge ${st.j + 1} joins the top pair`;
      V.pairs.body.innerHTML = tab.length ? `<table class="lg-tbl"><tr><th>#</th><th>pair</th><th>new token</th><th style="text-align:right">count</th></tr>${tab.map((p, r) => `<tr class="${r === 0 && !done ? 'top' : ''}" data-a="${p.a}" data-b="${p.b}"><td>${r + 1}</td><td>${chip(p.a)} + ${chip(p.b)}</td><td><span class="lg-chip">${esc(vis(bpe.tok(p.a) + bpe.tok(p.b)))}</span></td><td class="n"><i class="bar" style="width:${(3 * p.n / mx).toFixed(2)}em"></i>${p.n}</td></tr>`).join('')}</table>` : '<p class="pg-note">Every word is a single token: there are no pairs left.</p>';
      const rs = [...V.pairs.body.querySelectorAll('tr[data-a]')];
      clipItems(V.pairs.body, rs, n => moreRow(rs[0], 4, `+ ${n} more of the top ${rs.length} pairs`));
    }
    function renderVocab() {
      const Vs = bpe.vsize[st.j], rows = [], lo = Math.max(0, st.j - 40);   // the panel never holds more than 40 rows
      for (let m = st.j - 1; m >= lo; m--) { const g = bpe.merges[m]; rows.push(`<tr data-m="${m}"><td class="n">${g.id}</td><td>${chip(g.a)} + ${chip(g.b)} → ${chip(g.id)}</td><td class="n">${g.n}</td></tr>`); }
      V.vocab.info.textContent = `${Vs} tokens = ${bpe.base.length} characters + ${Vs - bpe.base.length} merged`;
      V.vocab.body.innerHTML = `<p class="lg-vbh">${bpe.base.length} base characters (ids 0 to ${bpe.base.length - 1})</p><div class="lg-vb lg-vb2" aria-label="Base characters">${bpe.base.map((c, i) => chip(i, ` title="id ${i}"`)).join('')}</div>`
        + (rows.length ? `<table class="lg-tbl"><tr><th style="text-align:right">id</th><th>merge (newest first)</th><th style="text-align:right">count</th></tr>${rows.join('')}</table>` : '<p class="pg-note">No merges yet: the vocabulary is just the characters.</p>');
      const vb = V.vocab.body.querySelector('.lg-vb');
      clipItems(vb, [...vb.children], n => moreChip(vb, `+ ${n}`));
      const rs = [...V.vocab.body.querySelectorAll('tr[data-m]')];
      clipItems(V.vocab.body, rs, n => { const k = n + lo; moreRow(rs[0], 3, `+ ${k} earlier merge${k === 1 ? '' : 's'}: drag "Merges learned" back to see ${k === 1 ? 'it' : 'them'}`); });
    }
    function ownEnc() { return A.encode(bpe, st.sent, st.j, true); }
    function renderOwn() {
      if (V.part !== 'tok') return;
      const e = ownEnc();
      V.own.info.textContent = e.ids.length ? `${e.ids.length} tokens for ${e.normalized.length} characters${e.unknown ? ` · ${e.unknown} unknown character${e.unknown > 1 ? 's' : ''}` : ''} · click to see each merge applied` : 'type a sentence in the rail';
      V.own.body.innerHTML = `<div class="lg-own">${e.ids.map(t => t >= 0 ? chip(t, ` title="id ${t}"`) : `<span class="lg-chip lg-msg" title="not in the vocabulary">${esc(bpe.tok(t))}?</span>`).join('')}</div>`;
      const ow = V.own.body.firstChild;
      clipItems(V.own.body, [...ow.children], n => moreChip(ow, `+ ${n} more: click to see all`));
    }
    function metricsTok() {
      const n = bpe.tokensAt[st.j];
      metTok.set(String(n), String(bpe.vsize[st.j]), (bpe.nChars / n).toFixed(2));
      tokNote.textContent = `${bpe.merges.length} merges learned before every pair occurred only once. Character level: ${bpe.nChars} tokens, ${bpe.base.length} symbols. Word level: ${bpe.nChunks} tokens but ${bpe.nWordTypes} symbols, and any new word is unknown.`;
    }
    // highlight what the inspected thing refers to, in the token views
    function applyHL() {
      const a = insp ? insp.active() : null;
      L.stage.querySelectorAll('.lg-t.hl').forEach(e => e.classList.remove('hl'));
      L.stage.querySelectorAll('tr.on').forEach(e => e.classList.remove('on'));
      if (!a) return;
      if (V.part === 'tok' && V.text) {
        const spans = V.text.body.querySelectorAll('.lg-t');
        if (a.kind === 'tok') spans.forEach(e => { if (+e.dataset.t === a.id) e.classList.add('hl'); });
        let pa = null, pb = null, id = null;
        if (a.kind === 'pair') { pa = a.a; pb = a.b; }
        if (a.kind === 'merge') { const g = bpe.merges[a.id]; if (a.id < st.j) id = g.id; else { pa = g.a; pb = g.b; } }
        if (id != null) spans.forEach(e => { if (+e.dataset.t === id) e.classList.add('hl'); });
        if (pa != null) for (let i = 0; i + 1 < spans.length; i++) if (+spans[i].dataset.t === pa && +spans[i + 1].dataset.t === pb && !spans[i + 1].classList.contains('cs')) { spans[i].classList.add('hl'); spans[i + 1].classList.add('hl'); i++; }
        if (a.kind === 'pair') { const r = V.pairs.body.querySelector(`tr[data-a="${a.a}"][data-b="${a.b}"]`); r && r.classList.add('on'); }
        if (a.kind === 'merge') { const r = V.vocab.body.querySelector(`tr[data-m="${a.id}"]`); r && r.classList.add('on'); }
      }
      if (V.part === 'lm' && V.held && (a.kind === 'ho')) { const e = V.held.body.querySelector(`.lg-t[data-i="${a.id}"]`); e && e.classList.add('hl'); }
      if (V.part === 'dec' && a.kind === 'gtok') { const pn = a.s === 'A' ? V.a : V.b, e = pn && pn.body.querySelector(`.lg-t[data-t="${a.t}"]`); e && e.classList.add('hl'); }
    }
    // the chart of token counts against merges
    let chartBox = null;
    function chartJ(p) { if (!chartBox) return null; const { x0, x1, Mx } = chartBox; if (p.x < x0 - 8 || p.x > x1 + 8) return null; return Math.max(0, Math.min(Mx, Math.round((p.x - x0) / (x1 - x0) * Mx))); }
    function drawChart() {
      if (V.part !== 'tok' || !V.chart.visible()) return;
      const C = PG.col(), { ctx, w, h } = V.chart.fit(), Mx = Math.max(1, bpe.merges.length);
      ctx.fillStyle = C.surface; ctx.fillRect(0, 0, w, h);
      const x0 = 46, x1 = w - 44, y0 = 24, y1 = h - 26, top = bpe.nChars * 1.06, vtop = Math.max(bpe.vsize[bpe.vsize.length - 1], bpe.base.length) * 1.15;
      chartBox = { x0, x1, Mx };
      const X = j => x0 + (x1 - x0) * j / Mx, Y = v => y1 - (y1 - y0) * v / top, YV = v => y1 - (y1 - y0) * v / vtop;
      ctx.strokeStyle = C.line; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x0, y1); ctx.lineTo(x1, y1); ctx.lineTo(x1, y0); ctx.stroke();
      for (let i = 0; i <= 4; i++) { const v = top * i / 4.24; PG.text(ctx, String(Math.round(v)), x0 - 4, Y(v), { C, size: 10, align: 'right', color: C.ink2 }); const vv = vtop * i / 4.6; PG.text(ctx, String(Math.round(vv)), x1 + 4, YV(vv), { C, size: 10, color: C.purple }); }
      PG.text(ctx, '0', x0, y1 + 10, { C, size: 10, align: 'center', color: C.ink2 }); PG.text(ctx, `${Mx} merges`, x1, y1 + 10, { C, size: 10, align: 'right', color: C.ink2 });
      const hline = (v, col, lab) => { ctx.strokeStyle = col; ctx.setLineDash([5, 4]); ctx.lineWidth = 1.4; ctx.beginPath(); ctx.moveTo(x0, Y(v)); ctx.lineTo(x1, Y(v)); ctx.stroke(); ctx.setLineDash([]); PG.text(ctx, lab, x0 + 6, Y(v) - 7, { C, size: 10.5, color: col, halo: true, bold: true }); };
      hline(bpe.nChars, C.slate, `character level: ${bpe.nChars} tokens`);
      hline(bpe.nChunks, C.orange, `word level: ${bpe.nChunks} tokens (${bpe.nWordTypes}-word vocabulary)`);
      ctx.beginPath(); bpe.tokensAt.forEach((v, j) => (j ? ctx.lineTo(X(j), Y(v)) : ctx.moveTo(X(j), Y(v)))); ctx.strokeStyle = C.blue; ctx.lineWidth = 2.4; ctx.stroke();
      ctx.beginPath(); bpe.vsize.forEach((v, j) => (j ? ctx.lineTo(X(j), YV(v)) : ctx.moveTo(X(j), YV(v)))); ctx.strokeStyle = C.purple; ctx.lineWidth = 1.8; ctx.stroke();
      const a = insp.active(), hj = a && a.kind === 'chart' ? a.id : null;
      for (const [j, strong] of [[st.j, true], [hj, false]]) {
        if (j == null) continue;
        ctx.strokeStyle = strong ? C.ink : PG.rgba(C.ink, 0.35); ctx.lineWidth = strong ? 1.4 : 1; ctx.beginPath(); ctx.moveTo(X(j), y0); ctx.lineTo(X(j), y1); ctx.stroke();
        if (strong) { PG.marker(ctx, X(j), Y(bpe.tokensAt[j]), 4.5, 0, C.blue, C.surface, 1.5); PG.marker(ctx, X(j), YV(bpe.vsize[j]), 4, 1, C.purple, C.surface, 1.5); }
      }
      PG.text(ctx, `BPE tokens: ${bpe.tokensAt[st.j]}`, x0 + 6, 12, { C, size: 11, bold: true, color: C.blue });
      PG.text(ctx, `vocabulary: ${bpe.vsize[st.j]} (right axis)`, x1, 12, { C, size: 11, bold: true, color: C.purple, align: 'right' });
    }

    /* ---------- (b) language model views ---------- */
    const lmPos = () => {
      const cs = getCS(lmJ()), a = insp.active(), ok = i => i != null && i >= cs.split && i < cs.seq.length;
      return a && a.kind === 'ho' && ok(a.id) ? a.id : ok(st.lmPos) ? st.lmPos : cs.split;
    };
    function renderHeld() {
      const j = lmJ(), cs = getCS(j), ev = getEval(j, st.n), pos = lmPos(), out = [];
      for (let i = cs.split; i < cs.seq.length; i++) {
        const t = cs.seq[i], b = -Math.log2(ev.held.p[i - cs.split]);
        out.push(`<span class="lg-t h${bin(b)}${i === pos ? ' sel' : ''}" data-i="${i}" title="${b.toFixed(2)} bits">${esc(ltok(t))}</span>`);
      }
      V.held.body.innerHTML = `<div class="lg-clip"><div class="lg-txt">${out.join('') || '<span class="pg-note">The text is too short to hold out a part.</span>'}</div></div>`;
      fitPage(V.held, V.held.body.querySelector('.lg-t.sel'));   // the page that holds the selected token
      const sw = [0, 1, 2, 3, 4, 5].map(k => `<i class="lg-t h${k}" style="cursor:default"></i>`).join('');
      V.held.info.innerHTML = `${cs.seq.length - cs.split} tokens the model never saw · <span class="lg-leg">0 ${sw} 8+ bits</span>`;
      markContext(); applyHL();
    }
    function markContext() {
      if (!V.held) return;
      V.held.body.querySelectorAll('.cx,.sel').forEach(e => e.classList.remove('cx', 'sel'));
      const pos = lmPos();
      for (let i = pos - st.n + 1; i < pos; i++) { const e = V.held.body.querySelector(`.lg-t[data-i="${i}"]`); e && e.classList.add('cx'); }
      const e = V.held.body.querySelector(`.lg-t[data-i="${pos}"]`); e && e.classList.add('sel');
    }
    let barRects = [];
    function barHit(p) { const r = barRects.find(b => p.x >= b.x - 1 && p.x <= b.x + b.w + 1 && p.y >= b.y0 && p.y <= b.y1); return r ? r.w0 : null; }
    function nextDist() {
      const j = lmJ(), cs = getCS(j), lm = getLM(j, st.n), pos = lmPos(), hist = cs.seq.slice(Math.max(0, pos - st.n + 1), pos);
      return { cs, lm, pos, hist, p: A.dist(lm, hist, smObj()), actual: cs.seq[pos] };
    }
    function drawBars() {
      if (V.part !== 'lm' || !V.bars.visible()) return;
      const C = PG.col(), { ctx, w, h } = V.bars.fit(), d = nextDist(), ord = A.rank(d.p);
      ctx.fillStyle = C.surface; ctx.fillRect(0, 0, w, h);
      const nb = Math.max(6, Math.min(18, Math.floor((w - 60) / 30)));
      let show = ord.slice(0, nb); const inTop = show.includes(d.actual);
      if (!inTop) show = show.slice(0, nb - 1).concat([d.actual]);
      const rest = 1 - show.reduce((s, i) => s + d.p[i], 0);
      const x0 = 34, x1 = w - 10, y0 = 40, y1 = h - 40, slot = (x1 - x0) / (show.length + 1), mx = Math.max(...show.map(i => d.p[i]), rest, 0.05);
      const Y = v => y1 - (y1 - y0) * v / mx;
      ctx.strokeStyle = C.line; ctx.beginPath(); ctx.moveTo(x0, y1); ctx.lineTo(x1, y1); ctx.stroke();
      for (const v of [mx / 2, mx]) { PG.text(ctx, v.toFixed(2), x0 - 4, Y(v), { C, size: 9.5, align: 'right', color: C.ink2 }); ctx.strokeStyle = PG.rgba(C.line, 0.6); ctx.beginPath(); ctx.moveTo(x0, Y(v)); ctx.lineTo(x1, Y(v)); ctx.stroke(); }
      const a = insp.active(), hw = a && a.kind === 'cand' ? a.id : null;
      barRects = [];
      show.forEach((i, r) => {
        const x = x0 + r * slot + slot * 0.15, bw = slot * 0.7, act = i === d.actual, gap = !inTop && r === show.length - 1 ? slot * 0.3 : 0;
        const col = act ? C.teal : C.blue;
        ctx.fillStyle = PG.rgba(col, hw == null || hw === i ? 0.88 : 0.45); ctx.fillRect(x + gap, Y(d.p[i]), bw, y1 - Y(d.p[i]));
        if (hw === i) { ctx.strokeStyle = C.purple; ctx.lineWidth = 2; ctx.strokeRect(x + gap - 1, Y(d.p[i]) - 1, bw + 2, y1 - Y(d.p[i]) + 2); }
        barRects.push({ x: x + gap, w: bw, y0, y1: h, w0: i });
        const lab = vis(ltok(i)); ctx.save(); ctx.translate(x + gap + bw / 2, y1 + 6); if (lab.length > 2) ctx.rotate(-0.6);
        PG.text(ctx, lab.length > 8 ? lab.slice(0, 7) + '…' : lab, 0, 0, { C, size: 11, mono: true, align: lab.length > 2 ? 'right' : 'center', base: 'top', color: act ? C.teal : C.ink, bold: act }); ctx.restore();
      });
      const xr = x0 + show.length * slot + slot * 0.15;
      ctx.fillStyle = PG.rgba(C.slate, 0.35); ctx.fillRect(xr, Y(rest), slot * 0.7, y1 - Y(rest));
      PG.text(ctx, 'rest', xr + slot * 0.35, y1 + 8, { C, size: 10, align: 'center', base: 'top', color: C.ink2 });
      const ctxs = d.hist.map(t => ltok(t)).join('');
      PG.text(ctx, `P(next token | "${vis(ctxs)}")`, 10, 13, { C, size: 12, bold: true, mono: true });
      PG.text(ctx, `actual next: "${vis(ltok(d.actual))}" p = ${d.p[d.actual].toFixed(3)} · ${(-Math.log2(d.p[d.actual])).toFixed(2)} bits${inTop ? '' : ' (outside the top bars)'}`, 10, 29, { C, size: 11, color: C.teal, bold: true });
    }
    let curvePts = [];
    function curveHit(p) { let b = null, bd = 30; curvePts.forEach(q => { const dd = Math.abs(p.x - q.x); if (dd < bd) { bd = dd; b = q.n; } }); return b; }
    function drawCurve() {
      if (V.part !== 'lm' || !V.curve.visible()) return;
      const C = PG.col(), { ctx, w, h } = V.curve.fit(), j = lmJ(), E = [1, 2, 3, 4].map(n => getEval(j, n));
      ctx.fillStyle = C.surface; ctx.fillRect(0, 0, w, h);
      const vals = E.flatMap(e => [e.held.pp, e.train.pp]).filter(isFinite), lo = Math.max(1, Math.min(...vals) * 0.8), hi = Math.max(...vals) * 1.25;
      const x0 = 46, x1 = w - 18, y0 = 30, y1 = h - 28, X = n => x0 + (x1 - x0) * (n - 1) / 3, Y = v => y1 - (y1 - y0) * (Math.log(v) - Math.log(lo)) / (Math.log(hi) - Math.log(lo));
      ctx.strokeStyle = C.line; ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x0, y1); ctx.lineTo(x1, y1); ctx.stroke();
      const ticks = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000].filter(v => v >= lo && v <= hi);
      ticks.forEach(v => { PG.text(ctx, String(v), x0 - 4, Y(v), { C, size: 9.5, align: 'right', color: C.ink2 }); ctx.strokeStyle = PG.rgba(C.line, 0.5); ctx.beginPath(); ctx.moveTo(x0, Y(v)); ctx.lineTo(x1, Y(v)); ctx.stroke(); });
      curvePts = [1, 2, 3, 4].map(n => ({ n, x: X(n) }));
      const a = insp.active(), hn = a && a.kind === 'pp' ? a.id : null;
      [1, 2, 3, 4].forEach(n => PG.text(ctx, `n = ${n}`, X(n), y1 + 12, { C, size: 10.5, align: 'center', bold: n === st.n, color: n === st.n ? C.ink : C.ink2 }));
      if (hn) { ctx.fillStyle = PG.rgba(C.purple, 0.08); ctx.fillRect(X(hn) - 18, y0, 36, y1 - y0); }
      for (const [key, col, lab] of [['train', C.blue, 'training text'], ['held', C.orange, 'held-out text']]) {
        ctx.beginPath(); E.forEach((e, i) => { const v = e[key].pp, x = X(i + 1), y = Y(v); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }); ctx.strokeStyle = col; ctx.lineWidth = 2.2; ctx.stroke();
        E.forEach((e, i) => { const v = e[key].pp; PG.marker(ctx, X(i + 1), Y(v), i + 1 === st.n ? 5.5 : 3.6, key === 'train' ? 0 : 1, col, C.surface, 1.4); if (i + 1 === st.n || i + 1 === hn) PG.text(ctx, v.toFixed(1), X(i + 1) + 8, Y(v) + (key === 'train' ? 9 : -9), { C, size: 10.5, bold: true, color: col, halo: true }); });
        PG.text(ctx, lab, key === 'train' ? x0 + 6 : x1, 12, { C, size: 11, bold: true, color: col, align: key === 'train' ? 'left' : 'right' });
      }
      PG.text(ctx, `perplexity (log scale) · ${st.unit === 'char' ? 'characters' : 'BPE tokens'}`, w / 2, y0 - 8, { C, size: 10, align: 'center', color: C.ink2 });
    }
    function metricsLM() {
      const j = lmJ(), e = getEval(j, st.n), cs = getCS(j);
      metLM.set(F(e.held.pp, 2), F(e.bpc, 3), F(e.train.pp, 2));
      lmNote.innerHTML = `${cs.V} tokens in the vocabulary (V), ${cs.split} training tokens, ${cs.seq.length - cs.split} held out (the last 15 % of the text).` + (st.unit === 'bpe' ? ` The BPE tokens come from ${cs.J} merges learned again from the training part only (part (a) learns from the whole text), so the held-out text stays unseen.` : ' The characters are those of the training part.') + (cs.nUnk ? ` ${cs.nUnk} held-out character${cs.nUnk > 1 ? 's' : ''} never seen in training count as the unknown symbol \uFFFD, one entry of V.` : ' V includes one unknown symbol \uFFFD for characters the training text never used.') + ' Bits per character compares character and BPE models fairly; perplexity per token does not.';
    }

    /* ---------- (c) decoding views ---------- */
    const sideLabel = s => { const o = st.dec[s]; if (o.m === 'greedy') return 'Greedy' + (o.r > 1 ? ` · penalty ${o.r}` : ''); if (o.m === 'beam') return `Beam search · width ${o.b}`; const f = [`T ${o.t}`]; if (o.k) f.push(`top-k ${o.k}`); if (o.p < 1) f.push(`top-p ${o.p}`); if (o.mp) f.push(`min-p ${o.mp}`); if (o.r > 1) f.push(`penalty ${o.r}`); return 'Sampling · ' + f.join(' · '); };
    function renderDecText() {
      if (V.part !== 'dec') return;
      const g = getGen();
      runDec.info(st.shown <= 0 ? 'The prompt alone: press Write' : st.shown >= st.len ? `All ${st.len} tokens written · Write replays` : `Token ${st.shown} of ${st.len}`);
      for (const [pn, s] of [[V.a, 'A'], [V.b, 'B']]) {
        const r = g[s], toks = r.ids.slice(0, st.shown).map((t, i) => `<span class="lg-t h${bin(r.bits[i])}${st.sel.s === s && st.sel.t === i ? ' sel' : ''}" data-t="${i}" title="step ${i + 1}: ${r.bits[i].toFixed(2)} bits">${esc(ltok(t))}</span>`).join('');
        pn.title.textContent = sideLabel(s); abPanel(pn, s);
        const mb = r.bits.slice(0, st.shown); pn.info.textContent = st.shown ? `${(mb.reduce((x, y) => x + y, 0) / mb.length).toFixed(2)} bits per token` : '';
        pn.body.innerHTML = `<div class="lg-clip"><div class="lg-txt"><span class="lg-pr">${esc(g.pr.ids.map(t => ltok(t)).join(''))}</span>${toks}</div></div>`;
        // the page that holds the selected step (or the newest token while writing)
        const ft = st.sel.t < st.shown ? st.sel.t : st.shown - 1;
        fitPage(pn, ft >= 0 ? pn.body.querySelector(`.lg-t[data-t="${ft}"]`) : null);
      }
      applyHL();
    }
    function metricsDec() {
      const g = getGen(), avg = b => b.length ? (b.reduce((x, y) => x + y, 0) / b.length).toFixed(2) : '–';
      let same = 0; while (same < st.len && g.A.ids[same] === g.B.ids[same]) same++;
      metDec.set(avg(g.A.bits), avg(g.B.bits), same >= st.len ? 'all steps' : `${same} step${same === 1 ? '' : 's'}`);
      const pr = g.pr, msgs = [];
      if (pr.unknown) msgs.push(`${pr.unknown} prompt character${pr.unknown > 1 ? 's are' : ' is'} not in the vocabulary and ${pr.unknown > 1 ? 'were' : 'was'} dropped.`);
      if (pr.dropped) msgs.push('The trailing space of the prompt was dropped: BPE glues a space to the next word, so a bare space token almost never occurs in its training text.');
      if (!pr.ids.length) msgs.push('The prompt is empty, so the first tokens come from the unigram (n = 1) counts.');
      decNote.textContent = msgs.length ? msgs.join(' ') : methodNote();
    }
    const selStep = () => { const a = insp.active(); return a && a.kind === 'gtok' ? { s: a.s, t: a.t } : st.sel; };
    function drawView() {
      if (V.part !== 'dec' || !V.view.visible()) return;
      const C = PG.col(), { ctx, w, h } = V.view.fit(), g = getGen(), sel = selStep();
      ctx.fillStyle = C.surface; ctx.fillRect(0, 0, w, h);
      if (!st.shown) { PG.text(ctx, 'Press Write or Next token to generate.', w / 2, h / 2, { C, size: 13, align: 'center', color: C.ink2 }); return; }
      const t = Math.min(sel.t, st.shown - 1), r = g[sel.s];
      if (r.m === 'beam') drawBeam(ctx, w, h, C, r.beam, t, sel.s);
      else drawPipe(ctx, w, h, C, r.steps[t], r.m, sel.s);
    }
    function barsPanel(ctx, C, x, y, pw, ph, vals, ids, opt) {
      const mx = Math.max(...ids.map(i => vals[i]), 1e-9), bw = pw / ids.length;
      PG.text(ctx, opt.title, x, y - 10, { C, size: 11, bold: true, color: opt.color || C.ink });
      ctx.strokeStyle = C.line; ctx.beginPath(); ctx.moveTo(x, y + ph); ctx.lineTo(x + pw, y + ph); ctx.stroke();
      ids.forEach((i, r) => {
        const v = vals[i], bh = ph * v / mx, bx = x + r * bw + bw * 0.12, off = opt.off && opt.off(i);
        ctx.fillStyle = off ? PG.rgba(C.slate, 0.25) : PG.rgba(i === opt.pick ? C.gold : (opt.color || C.blue), 0.85);
        ctx.fillRect(bx, y + ph - bh, bw * 0.76, bh);
        if (i === opt.pick) { ctx.strokeStyle = C.ink; ctx.lineWidth = 1.6; ctx.strokeRect(bx - 0.5, y + ph - bh - 0.5, bw * 0.76 + 1, bh + 1); }
        if (off) PG.text(ctx, off, bx + bw * 0.38, y + ph - 7, { C, size: 9, align: 'center', bold: true, color: C.ink2 });
        if (bw > 13) { const lab = vis(ltok(i)); PG.text(ctx, lab.length > 5 ? lab.slice(0, 4) + '…' : lab, bx + bw * 0.38, y + ph + 9, { C, size: bw > 26 ? 10.5 : 9, mono: true, align: 'center', color: i === opt.pick ? C.ink : C.ink2, bold: i === opt.pick }); }
      });
      PG.text(ctx, `max ${mx.toFixed(3)}`, x + pw, y - 10, { C, size: 9.5, align: 'right', color: C.ink2 });
    }
    function drawPipe(ctx, w, h, C, s, m, side) {
      const tr = s.tr, R = Math.max(5, Math.min(14, Math.floor((w - 60) / 3 / 18)));
      let ids = tr.order.slice(0, R); if (!ids.includes(s.pick)) ids = ids.slice(0, R - 1).concat([s.pick]);
      const top = 34, ph = Math.max(40, h * 0.5 - top), gap = 18, pw = (w - 24 - 2 * gap) / 3;
      PG.text(ctx, `${side} · step ${s.t + 1}: after "${vis(s.ctx.map(t => ltok(t)).join(''))}" the model picked "${vis(ltok(s.pick))}"`, 12, 12, { C, size: 12, bold: true });
      const why = i => (tr.keep[i] ? '' : !tr.keepK[i] ? 'k' : !tr.keepP[i] ? 'p' : 'm');
      barsPanel(ctx, C, 12, top + 14, pw, ph, s.p, ids, { title: '1 · model p', color: C.blue, pick: s.pick });
      if (m === 'greedy') {
        barsPanel(ctx, C, 12 + pw + gap, top + 14, pw, ph, tr.pen, ids, { title: tr.rep > 1 ? `2 · penalty θ = ${tr.rep}` : '2 · no penalty', color: C.teal, pick: s.pick });
        barsPanel(ctx, C, 12 + 2 * (pw + gap), top + 14, pw, ph, tr.pen, ids, { title: '3 · argmax: the tallest bar', color: C.purple, pick: s.pick });
        PG.text(ctx, 'Greedy decoding draws no random number: it always takes the most likely token, so it can loop.', 12, h - 22, { C, size: 11.5, color: C.ink2 });
        return;
      }
      barsPanel(ctx, C, 12 + pw + gap, top + 14, pw, ph, tr.temp, ids, { title: `2 · ${tr.rep > 1 ? `penalty ${tr.rep}, ` : ''}T = ${PG.fmt(tr.T, 2)}`, color: C.teal, pick: s.pick });
      barsPanel(ctx, C, 12 + 2 * (pw + gap), top + 14, pw, ph, tr.q, ids, { title: `3 · filtered, renormalized (${tr.nKeep} kept)`, color: C.purple, pick: s.pick, off: i => why(i) });
      // 4 · the inverse CDF: kept tokens laid end to end in rank order, and the uniform u
      const yb = top + 14 + ph + 40, bh = Math.min(30, h - yb - 30), x0 = 12, x1 = w - 12, X = v => x0 + (x1 - x0) * v;
      PG.text(ctx, '4 · inverse CDF: the token whose segment holds u wins', x0, yb - 12, { C, size: 11, bold: true });
      if (bh < 8) return;
      (s.walk || []).forEach((sg, r) => { ctx.fillStyle = PG.rgba(sg.i === s.pick ? C.gold : r % 2 ? C.purple : C.teal, sg.i === s.pick ? 0.9 : 0.35); ctx.fillRect(X(sg.lo), yb, Math.max(0.5, X(sg.hi) - X(sg.lo)), bh); });
      let cum = 0; const kept = tr.order.filter(i => tr.keep[i]);
      kept.forEach(i => { const lo = cum; cum += tr.q[i]; if (X(cum) - X(lo) > 18) PG.text(ctx, vis(ltok(i)).slice(0, Math.floor((X(cum) - X(lo)) / 7)), (X(lo) + X(cum)) / 2, yb + bh / 2, { C, size: 10.5, mono: true, align: 'center', color: C.ink }); });
      ctx.strokeStyle = C.line; ctx.strokeRect(x0, yb, x1 - x0, bh);
      const pk = (s.walk || []).find(sg => sg.i === s.pick);
      if (pk) { ctx.strokeStyle = C.ink; ctx.lineWidth = 2; ctx.strokeRect(X(pk.lo), yb - 1, X(pk.hi) - X(pk.lo), bh + 2); }
      const xu = X(s.u);
      ctx.strokeStyle = C.rose; ctx.lineWidth = 2.4; ctx.beginPath(); ctx.moveTo(xu, yb - 8); ctx.lineTo(xu, yb + bh + 8); ctx.stroke();
      PG.text(ctx, `u = ${s.u.toFixed(3)}`, Math.min(x1 - 50, Math.max(x0 + 30, xu)), yb + bh + 16, { C, size: 11, bold: true, align: 'center', color: C.rose, halo: true });
      PG.text(ctx, '0', x0, yb + bh + 16, { C, size: 10, color: C.ink2 }); PG.text(ctx, '1', x1, yb + bh + 16, { C, size: 10, align: 'right', color: C.ink2 });
    }
    function drawBeam(ctx, w, h, C, b, t, side) {
      const L2 = b.levels.length, W = Math.min(L2, Math.max(3, Math.floor((w - 40) / 92))), t0 = Math.max(0, Math.min(t - Math.floor(W / 2), L2 - W));
      const Bw = b.levels[0].kept.length, rows = Math.max(...b.levels.slice(t0, t0 + W).map(l => l.kept.length)) + 2;
      const top = 34, colW = (w - 70) / W, rowH = Math.min(34, (h - top - 16) / rows), nh = Math.min(24, rowH - 6), nw = Math.min(86, colW - 14);
      const X = c => 62 + c * colW + colW / 2, Y = r => top + 8 + r * rowH + rowH / 2;
      PG.text(ctx, `${side} · beam search, width ${Bw}: levels ${t0 + 1}–${t0 + W} of ${L2}; node = token and total log p; purple = the returned text`, 12, 12, { C, size: 11.5, bold: true });
      ctx.fillStyle = PG.rgba(C.gold, 0.12); ctx.fillRect(X(t - t0) - colW / 2, top, colW, h - top - 4);
      // root or stubs
      const px = 30;
      if (t0 === 0) { PG.text(ctx, 'prompt', px, Y(0), { C, size: 10.5, align: 'center', bold: true, color: C.ink2 }); }
      const onPath = (lv, k) => b.path[lv] === k;
      for (let c = 0; c < W; c++) {
        const lv = t0 + c, lev = b.levels[lv];
        lev.kept.forEach((n, k) => {
          const x = X(c), y = Y(k), xp = c === 0 ? (t0 === 0 ? px + 22 : 40) : X(c - 1) + nw / 2, yp = c === 0 ? (t0 === 0 ? Y(0) : Y(n.parent)) : Y(n.parent);
          const hot = onPath(lv, k) && (lv === 0 || onPath(lv - 1, n.parent));
          ctx.strokeStyle = hot ? C.purple : PG.rgba(C.ink2, 0.45); ctx.lineWidth = hot ? 2.6 : 1.1; ctx.beginPath(); ctx.moveTo(xp, yp); ctx.lineTo(x - nw / 2, y); ctx.stroke();
        });
        lev.pruned.slice(0, Math.max(0, rows - lev.kept.length)).forEach((n, k) => {
          const x = X(c), y = Y(lev.kept.length + k), xp = c === 0 ? (t0 === 0 ? px + 22 : 40) : X(c - 1) + nw / 2, yp = c === 0 && t0 === 0 ? Y(0) : Y(n.parent);
          ctx.strokeStyle = PG.rgba(C.rose, 0.4); ctx.setLineDash([3, 3]); ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(xp, yp); ctx.lineTo(x - nw / 2, y); ctx.stroke(); ctx.setLineDash([]);
        });
      }
      for (let c = 0; c < W; c++) {
        const lv = t0 + c, lev = b.levels[lv];
        const node = (n, y, kind) => {
          const x = X(c) - nw / 2;
          ctx.fillStyle = kind === 'path' ? PG.rgba(C.purple, 0.2) : kind === 'cut' ? PG.rgba(C.rose, 0.08) : C.surface;
          ctx.strokeStyle = kind === 'path' ? C.purple : kind === 'cut' ? PG.rgba(C.rose, 0.7) : C.line; ctx.lineWidth = kind === 'path' ? 2 : 1;
          if (kind === 'cut') ctx.setLineDash([3, 3]);
          ctx.beginPath(); ctx.rect(x, y - nh / 2, nw, nh); ctx.fill(); ctx.stroke(); ctx.setLineDash([]);
          const lab = vis(ltok(n.tok));
          PG.text(ctx, lab.length > 7 ? lab.slice(0, 6) + '…' : lab, x + 4, y, { C, size: 11, mono: true, bold: kind === 'path', color: kind === 'cut' ? C.ink2 : C.ink });
          PG.text(ctx, n.score.toFixed(1), x + nw - 3, y, { C, size: 9.5, align: 'right', color: C.ink2 });
        };
        lev.kept.forEach((n, k) => node(n, Y(k), onPath(lv, k) ? 'path' : 'kept'));
        lev.pruned.slice(0, Math.max(0, rows - lev.kept.length)).forEach((n, k) => node(n, Y(lev.kept.length + k), 'cut'));
        PG.text(ctx, `step ${lv + 1}`, X(c), h - 8, { C, size: 10, align: 'center', color: lv === t ? C.ink : C.ink2, bold: lv === t });
      }
      if (t0 + W < L2) PG.text(ctx, '→', w - 10, h / 2, { C, size: 16, align: 'right', color: C.ink2 });
    }

    /* ---------- explain modes: Detective, Storyteller, Guess first (the edited setting, one step at a time) ---------- */
    let storyT = 0, genSeen = '';
    function stopStory() { if (storyT) { clearInterval(storyT); storyT = 0; } }
    function resetPlay() { stopStory(); st.sel = { s: st.edit, t: 0 }; st.rs = -1; st.guess = null; }
    const hiddenAns = () => st.mx === 'guess' && st.guess == null;
    function setMix(v) {
      stopAll();
      if (v !== 'classic' && st.mx === 'classic') {
        st.part0 = st.part; st.part = 'dec'; segPart.set('dec', true);
        // the modes explain the setting being edited: start on a sampling one when this one does not sample
        const o = st.edit === 'A' ? 'B' : 'A';
        if (st.dec[st.edit].m !== 'sample' && st.dec[o].m === 'sample') { st.edit = o; segEdit.set(o, true); }
      }
      if (v === 'classic' && st.mx !== 'classic') { st.part = st.part0 || 'dec'; segPart.set(st.part, true); st.shown = st.len; }
      st.mx = v; modeBar.set(v); grow.stick(v === 'classic');
      resetPlay(); insp.hover(null); insp.pin(null);
      buildStage(); syncRail(); save(); insp.refresh();
    }
    // the step the modes show: the edited setting's token st.sel.t, its pipeline numbers and its list of stages
    function mixStep() {
      const g = getGen(), r = g[st.edit];
      if (!r || r.m === 'beam' || !r.steps || !r.steps.length) return { g, r, s: null };
      st.sel.s = st.edit; st.sel.t = Math.max(0, Math.min(r.steps.length - 1, st.sel.t));
      const s = r.steps[st.sel.t];
      return { g, r, s, t: st.sel.t, pl: A.pipeline(s, KROWS), seq: r.m === 'greedy' ? SEQ_G : SEQ_S, greedy: r.m === 'greedy' };
    }
    const tokLab = (i, n) => { const l = vis(ltok(i)); return l.length > n ? l.slice(0, Math.max(1, n - 1)) + '…' : l; };
    const ctxTail = s => { const c = vis(s.ctx.map(x => ltok(x)).join('')); return !c ? '(none)' : c.length > 14 ? '…' + c.slice(-13) : c; };
    const shownOf = m => (st.mx === 'detective' ? st.len : st.mx === 'story' ? m.t + (st.rs >= m.seq.length - 1 ? 1 : 0) : m.t + (st.guess != null ? 1 : 0));
    const dhead = (t, extra) => `<p class="pg-dh">${t}${extra ? ` <span>· ${extra}</span>` : ''}</p>`;
    function renderMixText(m) {
      const pn = V.txt, g = m.g, r = m.r, pr = esc(g.pr.ids.map(t => ltok(t)).join(''));
      pn.title.textContent = `Setting ${st.edit}: ${sideLabel(st.edit)}`; abPanel(pn, st.edit);
      if (!m.s) {
        pn.info.textContent = '';
        pn.body.innerHTML = `<div class="lg-clip"><div class="lg-txt"><span class="lg-pr">${pr}</span>${r ? esc(r.ids.map(t => ltok(t)).join('')) : ''}</div></div>`;
        fitPage(pn); return;
      }
      const n = shownOf(m), cur = st.mx === 'guess' ? -1 : m.t;
      const toks = r.ids.slice(0, n).map((t, i) => `<span class="lg-t${i === cur ? ' sel' : ''}" data-t="${i}">${esc(ltok(t))}</span>`).join('');
      const q = st.mx !== 'detective' && n === m.t ? '<span class="lg-q" aria-label="the next token">?</span>' : '';
      pn.info.textContent = st.mx === 'guess' ? `score ${st.score[0]} of ${st.score[1]}` : `${n} of ${st.len} tokens written`;
      pn.body.innerHTML = `<div class="lg-clip"><div class="lg-txt"><span class="lg-pr">${pr}</span>${toks}${q}</div></div>`;
      fitPage(pn, pn.body.querySelector('.lg-q') || pn.body.querySelector('.lg-t.sel') || pn.body.querySelector(`.lg-t[data-t="${n - 1}"]`));
    }
    // the block diagram of one decoding step; boxes after stage `reach` are dimmed (Storyteller), unused ones too (greedy)
    function diagramSVG(m, reach) {
      const s = m.s, tr = s.tr, pl = m.pl, seq = m.seq, f = (x, d) => PG.fmt(x, d == null ? 2 : d);
      const used = id => seq.includes(id), done = id => used(id) && seq.indexOf(id) <= reach;
      const pin = insp.pinned && insp.pinned.kind === 'box' ? insp.pinned.id : null;
      const D = PG.dg({ sel: pin, dim: new Set(SEQ_S.filter(id => !done(id))) });
      const val = {
        ctx: `"${ctxTail(s)}"`, model: `p over ${pl.V} tokens`,
        pen: tr.rep > 1 ? `θ = ${f(tr.rep)} · ${pl.seen} seen` : 'off (θ = 1)', temp: `T = ${f(tr.T)}`,
        topk: tr.topk ? `k=${tr.topk} → ${pl.nK}` : `off → ${pl.nK}`, topp: tr.topp < 1 ? `p=${f(tr.topp)} → ${pl.nP}` : `off → ${pl.nP}`,
        minp: tr.minp ? `${f(tr.minp)} → ${pl.nKeep}` : `off → ${pl.nKeep}`, renorm: `Σ q = 1 (${pl.nKeep})`,
        sample: s.u == null ? '' : `u = ${f(s.u, 3)}`, token: `"${tokLab(s.pick, 8)}"`
      };
      const t1 = { ctx: 'Context h', model: `n-gram, n = ${st.n}`, pen: 'Repetition penalty', temp: '÷ T, softmax', topk: 'Top-k', topp: 'Top-p', minp: 'Min-p', renorm: 'Renormalize', sample: 'Inverse CDF', token: m.greedy ? 'Argmax' : 'Next token' };
      const col = { ctx: 'slate', model: 'blue', pen: 'teal', temp: 'purple', topk: 'orange', topp: 'orange', minp: 'orange', renorm: 'green', sample: 'rose', token: 'gold' };
      const t2 = id => (!used(id) ? 'not used' : !done(id) ? '…' : val[id]);
      // wide: two rows (the model, then the rule) 640 units across; narrow panels (phones): five rows of two, 340 across,
      // so the 12px text stays readable
      const VW = narrowMix() ? 340 : 640, BH = 50;
      const rows = VW === 640 ? [['ctx', 'model', 'pen', 'temp'], ['topk', 'topp', 'minp', 'renorm', 'sample', 'token']] : [0, 2, 4, 6, 8].map(k => SEQ_S.slice(k, k + 2));
      const Wb = VW === 640 ? [140, 94] : [158, 158, 158, 158, 158], top = VW === 640 ? [22, 106] : [8, 84, 160, 236, 312];
      const X = (r, i) => 8 + i * (Wb[r] + (rows[r].length > 1 ? (VW - 16 - rows[r].length * Wb[r]) / (rows[r].length - 1) : 0));
      let b = VW === 640 ? D.lab(8, 13, '1 · what the model says', 'h', 'start') + D.lab(72, 100, '2 · how the rule picks one token (tokens left after each filter)', 'h', 'start') : '';
      rows.forEach((row, r) => {
        row.slice(1).forEach((id, i) => (b += D.edge(X(r, i) + Wb[r], top[r] + BH / 2, X(r, i + 1), top[r] + BH / 2, done(id))));
        if (r + 1 < rows.length) {   // from the end of this row down to the start of the next
          const nx = rows[r + 1][0], mid = top[r] + BH + (top[r + 1] - top[r] - BH) / 2;
          b += `<path class="pg-e${done(m.greedy && nx !== 'token' && !used(nx) ? 'token' : nx) ? ' lit' : ''}" d="M${(X(r, row.length - 1) + Wb[r] / 2).toFixed(1)} ${top[r] + BH} V${mid.toFixed(1)} H${(X(r + 1, 0) + Wb[r + 1] / 2).toFixed(1)} V${top[r + 1]}"/>`;
        }
        row.forEach((id, i) => (b += D.node(id, X(r, i), top[r], Wb[r], BH, col[id], esc(t1[id]), esc(t2(id)), st.mx === 'story' && seq[reach] === id ? 'cur' : '')));
      });
      return mixSvg(VW, top[top.length - 1] + BH + 6, b, 'Block diagram of one decoding step: context, n-gram model, repetition penalty, temperature and softmax, top-k, top-p, min-p, renormalize, inverse CDF, next token');
    }
    const narrowMix = () => !!(V.diag && V.diag.clientWidth > 0 && V.diag.clientWidth < 560);
    const mixSvg = (VW, H, b, label) => `<svg class="pg-svg" viewBox="0 0 ${VW} ${Math.ceil(H)}" role="img" aria-label="${esc(label)}">${b}</svg>`;
    // the shares laid end to end: q of the kept tokens (sampling) or every token after the penalty (greedy), and u
    function barSVG(m, reach) {
      const VW = narrowMix() ? 340 : 640, wide = VW === 640;
      const s = m.s, pl = m.pl, D = PG.dg({}), X = v => 8 + (VW - 16) * v, at = id => m.seq.indexOf(id) >= 0 && m.seq.indexOf(id) <= reach;
      const showQ = m.greedy ? at('pen') : at('renorm'), showU = !m.greedy && at('sample'), showPick = at('token') || showU;
      const sum = pl.bar.length ? pl.bar[pl.bar.length - 1].hi : 0;
      let b = D.lab(8, 11, m.greedy ? (wide ? `all ${pl.V} tokens after the penalty, largest first: the shares add up to ${sum.toFixed(3)}; greedy takes the widest` : `${pl.V} tokens after the penalty: sum ${sum.toFixed(3)}`)
        : wide ? `the ${pl.nKeep} kept tokens, largest first: their q add up to ${sum.toFixed(3)}` : `q of the ${pl.nKeep} kept tokens: sum ${sum.toFixed(3)}`, 's', 'start');
      if (showQ) pl.bar.forEach((sg, k) => {
        const x = X(sg.lo), w = Math.max(0.6, X(sg.hi) - X(sg.lo)), pk = showPick && sg.i === s.pick;
        b += `<rect x="${x.toFixed(2)}" y="18" width="${w.toFixed(2)}" height="26" style="fill:var(--p-${pk ? 'gold' : k % 2 ? 'purple' : 'teal'});fill-opacity:${pk ? 0.85 : 0.32}"/>`;
        if (w > 20) b += `<text class="pg-lb s" x="${(x + w / 2).toFixed(2)}" y="35" text-anchor="middle">${esc(tokLab(sg.i, Math.floor(w / 7)))}</text>`;
      });
      else b += D.lab(VW / 2, 35, m.greedy ? 'appears after the penalty' : wide ? 'appears when the kept tokens are renormalized' : 'appears at Renormalize', 's', 'middle');
      b += `<rect x="8" y="18" width="${VW - 16}" height="26" style="fill:none;stroke:var(--line)"/>`;
      if (showQ && showPick && pl.pickSeg) b += `<rect x="${X(pl.pickSeg[0]).toFixed(2)}" y="17" width="${Math.max(1, X(pl.pickSeg[1]) - X(pl.pickSeg[0])).toFixed(2)}" height="28" style="fill:none;stroke:var(--ink);stroke-width:2"/>`;
      if (showU) { const xu = X(s.u); b += `<path d="M${xu.toFixed(2)} 12 V50" style="stroke:var(--p-rose);stroke-width:2.4"/>` + D.lab(Math.min(VW - 50, Math.max(50, xu)), 63, `u = ${s.u.toFixed(3)}`, '', 'middle', 'rose'); }
      b += D.lab(8, 63, '0', 's', 'start') + D.lab(VW - 8, 63, '1', 's', 'end');
      return mixSvg(VW, 68, b, 'The shares of the tokens laid end to end from 0 to 1');
    }
    // the top tokens at every stage (always KROWS rows, one row for the other tokens and one for the sums)
    function tableHTML(m, reach) {
      const s = m.s, tr = s.tr, pl = m.pl, f3 = x => x.toFixed(3), at = id => m.seq.indexOf(id) >= 0 && m.seq.indexOf(id) <= reach;
      const kept = r => (!r.keepK ? 'no: top-k' : at('topp') && !r.keepP ? 'no: top-p' : at('minp') && !r.keepM ? 'no: min-p' : 'yes');
      const nKept = at('minp') ? pl.nKeep : at('topp') ? pl.nP : pl.nK;
      const C = [{ h: 'p (model)', at: 'model', cell: r => f3(r.p), rest: f3(pl.rest.p), sum: f3(pl.total.p) }];
      if (m.greedy || tr.rep > 1) C.push({ h: 'after θ', at: 'pen', cell: r => f3(r.pen), rest: f3(pl.rest.pen), sum: f3(pl.total.pen) });
      if (!m.greedy) C.push(
        { h: 'after T', at: 'temp', cell: r => f3(r.temp), rest: f3(pl.rest.temp), sum: f3(pl.total.temp) },
        { h: 'kept', at: 'topk', cell: kept, rest: at('minp') ? `${pl.rest.kept} kept` : '', sum: `${nKept} kept`, off: r => kept(r) !== 'yes' },
        { h: 'q', at: 'renorm', cell: r => f3(r.q), rest: f3(pl.rest.q), sum: f3(pl.total.q) },
        { h: 'segment end', at: 'sample', cell: r => (r.seg ? f3(r.seg[1]) : '–'), rest: '', sum: '' });
      const showPick = at('token') || (!m.greedy && at('sample'));
      const td = (c, txt, cls) => `<td class="n${cls ? ' ' + cls : ''}">${at(c.at) ? txt : ''}</td>`;
      return `<table class="lg-tbl lg-ptbl"><tr><th>token (rank)</th>${C.map(c => `<th style="text-align:right">${c.h}</th>`).join('')}</tr>`
        + pl.rows.map(r => `<tr${showPick && r.pick ? ' class="pk"' : ''}><td>${r.rank}. ${chipL(r.i)}</td>${C.map(c => td(c, c.cell(r), c.off && c.off(r) ? 'off' : '')).join('')}</tr>`).join('')
        + `<tr><td>other ${pl.rest.n} tokens</td>${C.map(c => td(c, c.rest)).join('')}</tr>`
        + `<tr class="sum"><td>all ${pl.V} tokens</td>${C.map(c => td(c, c.sum)).join('')}</tr></table>`;
    }
    function verdictHTML(m, gid) {
      const s = m.s, tr = s.tr, ok = gid === s.pick, val = i => (m.greedy ? tr.pen[i] : tr.q[i]).toFixed(3), nm = m.greedy ? 'p after the penalty' : 'q';
      const txt = `${ok ? 'Right.' : 'Not this time.'} Setting ${st.edit} wrote "${esc(tokLab(s.pick, 12))}" (rank ${tr.order.indexOf(s.pick) + 1}, ${nm} = ${val(s.pick)}).`
        + (ok ? '' : ` You chose "${esc(tokLab(gid, 12))}" (${nm} = ${val(gid)}).`)
        + (m.greedy ? ' Greedy always writes rank 1.' : ` The draw u = ${s.u.toFixed(3)} decided: a token with share q wins with probability q.`);
      return `<div class="pg-verdict lg-vd" style="--c:var(--p-${ok ? 'green' : 'rose'})">${txt}</div>`;
    }
    function renderMix() {
      if (V.part !== 'mix' || !V.diag || !bpe) return;
      const g = getGen();
      // a new text (other settings, prompt, draws or model): the Storyteller and the game start again
      if (genSeen !== g.key) { if (genSeen && st.mx !== 'detective') { stopStory(); st.sel.t = 0; st.rs = -1; st.guess = null; } genSeen = g.key; }
      const m = mixStep();
      renderMixText(m); metricsDec();
      if (!m.s) {
        V.diag.innerHTML = `<p class="pg-note" style="padding:2em 1em;text-align:center">${m.r && m.r.m === 'beam' ? 'Beam search keeps several partial texts at once, so there is no single decoding step to take apart. Choose Greedy or Sample in the rail, or see the beam tree in Classic, part (c).' : 'Nothing generated yet.'}</p>`;
        return;
      }
      const parts = rch => dhead('Block diagram · <b>one decoding step</b>', 'click any box') + diagramSVG(m, rch)
        + dhead(m.greedy ? 'The shares laid end to end' : 'The kept tokens laid end to end', 'they add up to 1') + barSVG(m, rch)
        + dhead(`The ${m.pl.K} most likely tokens at every stage`) + tableHTML(m, rch);
      let h = '';
      if (st.mx === 'detective') {
        h += `<div class="lg-btns"><button type="button" class="btn" data-act="prev"${m.t ? '' : ' disabled'}>‹ Previous token</button><button type="button" class="btn" data-act="next"${m.t < st.len - 1 ? '' : ' disabled'}>Next token ›</button></div>`
          + `<p class="lg-st">Step ${m.t + 1} of ${st.len}: after "${esc(ctxTail(m.s))}" the rule wrote "${esc(tokLab(m.s.pick, 12))}". Click a token in the text to explain its step.</p>` + parts(m.seq.length - 1);
      } else if (st.mx === 'story') {
        const end = m.t >= m.r.steps.length - 1 && st.rs >= m.seq.length - 1;
        h += `<div class="lg-btns"><button type="button" class="btn primary" data-act="play">${storyT ? 'Pause' : 'Replay'}</button><button type="button" class="btn" data-act="back">‹ Step</button><button type="button" class="btn" data-act="fwd">Step ›</button><button type="button" class="btn" data-act="reset">Reset</button></div>`
          + `<p class="lg-st">Token ${m.t + 1} of ${st.len} · ${st.rs < 0 ? 'press Replay or Step ›' : `stage ${st.rs + 1} of ${m.seq.length}: ${STAGE[m.seq[st.rs]]}`}</p>` + parts(st.rs);
      } else {
        const last = m.t >= m.r.steps.length - 1;
        const reveal = vd => vd + `<div class="lg-btns"><button type="button" class="btn primary" data-act="gnext"${last ? ' disabled' : ''}>Next token ›</button></div>`
          + `<p class="lg-st">${last ? 'That was the last token: press "New random draws" or change a setting to play again.' : `Token ${m.t + 1} of ${st.len} · score ${st.score[0]} of ${st.score[1]}`}</p>` + parts(m.seq.length - 1);
        if (st.guess == null) {
          // the answer is laid out but invisible under the card, so revealing it keeps the lab's height
          const opts = A.guessOptions(m.s, NOPT);
          const card = PG.guessCard({ question: `After "<span class="lg-chip">${esc(ctxTail(m.s))}</span>", which token does setting ${st.edit} write next?${m.greedy ? '' : ' It samples, so the most likely token does not always win.'}`,
            options: opts.map(i => [String(i), esc(tokLab(i, 10)), 'blue']), score: st.score });
          h += `<div class="pg-gwrap"><div class="pg-ghide" aria-hidden="true" inert>${reveal(verdictHTML(m, m.s.pick))}</div>${card}</div>`;
        } else h += reveal(verdictHTML(m, st.guess));
      }
      V.diag.innerHTML = h;
    }
    function onMixClick(e) {
      const a = e.target.closest('[data-act]'), gs = e.target.closest('[data-guess]');
      if (gs && V.diag.contains(gs)) {
        if (st.guess != null) return;
        const m = mixStep(); if (!m.s) return;
        st.guess = +gs.dataset.guess; st.score[1]++; if (st.guess === m.s.pick) st.score[0]++;
        renderMix(); insp.refresh(); return;
      }
      if (!a || !V.diag.contains(a)) return;
      const act = a.dataset.act;
      if (act === 'prev' || act === 'next') { st.sel.t += act === 'next' ? 1 : -1; renderMix(); insp.refresh(); return; }   // mixStep keeps t in range
      if (act === 'gnext') { const m = mixStep(); if (m.s && m.t < m.r.steps.length - 1) { st.sel.t++; st.guess = null; insp.pin(null); renderMix(); insp.refresh(); } return; }
      story(act);
    }
    // Storyteller: one stage per step (900 ms when playing); after the last stage the token joins the text
    function story(act) {
      const m = mixStep(); if (!m.s) return;
      const last = m.seq.length - 1, Lx = m.r.steps.length;
      const fwd = () => { if (st.rs < last) st.rs++; else if (st.sel.t < Lx - 1) { st.sel.t++; st.rs = 0; } else return false; return true; };
      const show = () => insp.pin(st.rs >= 0 ? { kind: 'box', id: m.seq[st.rs] } : null);   // pinning repaints the panel
      if (act === 'play') {
        if (storyT) { stopStory(); renderMix(); return; }
        if (st.sel.t >= Lx - 1 && st.rs >= last) { st.sel.t = 0; st.rs = -1; }
        if (PG.reduced()) { st.sel.t = Lx - 1; st.rs = last; show(); return; }   // reduced motion: jump to the end
        storyT = setInterval(() => {
          if (!V.diag || !V.diag.isConnected || !L.stage.offsetParent) { stopStory(); return; }
          if (!fwd()) stopStory();
          show();
        }, 900);
        fwd(); show(); return;
      }
      stopStory();
      if (act === 'reset') { st.sel.t = 0; st.rs = -1; }
      if (act === 'fwd') fwd();
      if (act === 'back') { if (st.rs > 0) st.rs--; else if (st.sel.t > 0) { st.sel.t--; st.rs = last; } else st.rs = -1; }
      show();
    }
    // the Inspector in a mode: the step's summary, or the card of a box
    function stageLine(id, m) {
      const s = m.s, tr = s.tr, pl = m.pl, top = tr.order[0];
      switch (id) {
        case 'ctx': return `the model reads "${esc(ctxTail(s))}", the last ${st.n - 1} token${st.n === 2 ? '' : 's'} at most.`;
        case 'model': return `p(${chipL(s.pick)}) = ${s.p[s.pick].toFixed(4)}; the ${pl.V} probabilities add up to ${pl.total.p.toFixed(3)}.`;
        case 'pen': return tr.rep > 1 ? `θ = ${tr.rep} lowers the ${pl.seen} tokens already in the text.` : 'off (θ = 1).';
        case 'temp': return `T = ${PG.fmt(tr.T, 2)}: the top token's share goes from ${tr.pen[top].toFixed(3)} to ${tr.temp[top].toFixed(3)}.`;
        case 'topk': return tr.topk ? `keeps the ${tr.topk} most likely: ${pl.nK} left.` : `off: all ${pl.nK} stay.`;
        case 'topp': return tr.topp < 1 ? `keeps the smallest top set holding at least ${tr.topp}: ${pl.nP} left, holding ${pl.toppCum.toFixed(3)}.` : `off: ${pl.nP} stay.`;
        case 'minp': return tr.minp ? `drops shares below ${pl.minpCut.toFixed(4)}: ${pl.nKeep} left.` : `off: ${pl.nKeep} stay.`;
        case 'renorm': return `divides by the kept share ${pl.keptTemp.toFixed(4)}, so the ${pl.nKeep} values of q add up to 1.`;
        case 'sample': return `u = ${s.u.toFixed(4)} falls in the segment [${pl.pickSeg[0].toFixed(4)}, ${pl.pickSeg[1].toFixed(4)}) of ${chipL(s.pick)}.`;
        default: return m.greedy ? `the largest after the penalty: ${chipL(s.pick)} with ${tr.pen[s.pick].toFixed(4)}.` : `${chipL(s.pick)} joins the text (${s.bits.toFixed(2)} bits under q).`;
      }
    }
    function mixIdle() {
      const m = mixStep(), kick = MIXES.find(x => x[0] === st.mx)[1];
      if (!m.s) return { kicker: kick, title: m.r && m.r.m === 'beam' ? 'Beam search has no single draw' : 'Nothing to explain yet', body: '<p>Beam search keeps several partial texts and scores them all, so no single decoding step picks a token. Choose Greedy or Sample in the rail to take a step apart.</p>' };
      if (hiddenAns()) return { kicker: 'Guess first', title: 'Make your guess', body: `<p>The numbers open after you guess. Read the text so far, then choose the token you think setting ${st.edit} writes next.</p><p>${m.greedy ? 'Greedy decoding always writes the most likely token, so you are guessing what the model finds most likely.' : 'This setting samples: a token with share q wins with probability q, so even a perfect guesser misses sometimes.'}</p>` };
      if (st.mx === 'story' && st.rs < 0) return { kicker: 'Storyteller', title: `Token ${m.t + 1}: press Replay or Step ›`, body: '<p>Each step lights one box of the decoding step and pins its card here, with the numbers of this token. After the last box the token joins the text and the next token starts.</p>' };
      return { kicker: `${kick} · setting ${st.edit} · step ${m.t + 1}`, title: `${chipL(m.s.pick)} ${m.greedy ? 'is the most likely token' : `was picked by u = ${m.s.u.toFixed(3)}`}`, color: PG.col().gold,
        body: '<p>The diagram follows the probabilities from the model to one token. Each box changes them in one way:</p>',
        steps: m.seq.map(id => `<b>${STAGE[id]}:</b> ${stageLine(id, m)}`), foot: 'Click any box in the diagram for its formula with the numbers of this step.' };
    }
    function stageCard(id) {
      const m = mixStep(); if (!m.s) return null;
      const s = m.s, tr = s.tr, pl = m.pl, i = s.pick, C = PG.col(), kicker = `Setting ${st.edit} · step ${m.t + 1} · ${STAGE[id]}`;
      if (!m.seq.includes(id)) return { kicker, title: 'Not used by greedy decoding', color: C.slate, body: '<p>Greedy decoding writes the most likely token after the repetition penalty. Temperature, the filters and the random number u cannot change which token is most likely, so greedy skips them. Set the method to Sample to use this stage.</p>' };
      const list = tr.order.slice(0, 6).includes(i) ? tr.order.slice(0, 6) : tr.order.slice(0, 5).concat([i]);
      const tb = (head, f) => tbl(['token'].concat(head), list.map(x => [(x === i ? '<b>→</b> ' : '') + chipL(x)].concat(f(x))));
      const seg = new Map(pl.bar.map(b => [b.i, b]));
      const n4 = x => x.toFixed(4);
      if (id === 'ctx') return { kicker, title: `h = <span class="lg-chip">${esc(vis(s.ctx.map(x => ltok(x)).join(''))) || '(none)'}</span>`, color: C.slate,
        body: `<p>An n-gram model with n = ${st.n} reads only the last ${st.n - 1} token${st.n === 2 ? '' : 's'} of the prompt and the text written so far. Everything earlier is ignored, which is why a short context can fall into a loop.</p>`,
        rows: [['prompt tokens', String(m.g.pr.ids.length)], ['tokens written before this step', String(m.t)], ['tokens in the context', String(s.ctx.length)]] };
      if (id === 'model') {
        const c = probCard(s.ctx, i, `P(${chipL(i)} | h) = ${n4(s.p[i])}`, kicker, false);
        c.body += `<p>The model gives each of the ${pl.V} tokens a probability; they add up to ${pl.total.p.toFixed(3)}. This card shows the one for the token that was written.</p>`;
        return c;
      }
      if (id === 'pen') {
        const seen = tr.zp[i] !== tr.z[i];
        return { kicker, title: tr.rep > 1 ? `θ = ${tr.rep}: ${pl.seen} tokens pushed down` : 'Penalty off (θ = 1)', color: C.teal,
          body: (tr.rep > 1 ? `<p>Every token already in the prompt or the text (${pl.seen} of them) has its score z = log p multiplied by θ. Since z is negative, the score drops. Softmax then turns the scores back into probabilities that add up to 1.</p>` : '<p>With θ = 1 nothing changes: z′ = z = log p.</p>')
            + eq(`z_i'=${seen ? `\\theta z_i=${T.n(tr.rep, 2)}\\times(${T.n(tr.z[i], 3)})=${T.n(tr.zp[i], 3)}` : `z_i=\\log ${T.n(s.p[i], 4)}=${T.n(tr.z[i], 3)}`}`) + eq(`p_i'=\\frac{e^{z_i'}}{\\sum_j e^{z_j'}}=${T.n(tr.pen[i], 4)}`)
            + tb(['p', 'after θ'], x => [n4(s.p[x]), n4(tr.pen[x])]) };
      }
      if (id === 'temp') {
        const top = tr.order[0];
        return { kicker, title: `T = ${PG.fmt(tr.T, 2)}`, color: C.purple,
          body: `<p>Divide every score by the temperature T, then apply softmax. T below 1 sharpens the distribution (the top token gains); T above 1 flattens it (rare tokens gain). Here the top token goes from ${tr.pen[top].toFixed(3)} to ${tr.temp[top].toFixed(3)}.</p>`
            + eq(`s_i=\\frac{e^{z_i'/T}}{\\sum_j e^{z_j'/T}},\\qquad \\frac{z_i'}{T}=\\frac{${T.n(tr.zp[i], 3)}}{${T.n(tr.T, 2)}}=${T.n(tr.zp[i] / tr.T, 3)}`) + eq(`s_i=${T.n(tr.temp[i], 4)}`)
            + tb(['after θ', 'after T'], x => [n4(tr.pen[x]), n4(tr.temp[x])]) };
      }
      if (id === 'topk') return { kicker, title: tr.topk ? `Top-k, k = ${tr.topk}: ${pl.nK} left` : 'Top-k is off', color: C.orange,
        body: (tr.topk ? `<p>Keep only the ${tr.topk} tokens with the largest shares; the others get 0. Renormalizing the survivors gives the shares r that the next filter reads.</p>` : '<p>k = 0 turns the filter off: every token stays.</p>') + eq('\\text{kept}=\\{i:\\ \\text{rank}(i)\\le k\\}')
          + tb(['rank', 'after T', 'kept'], x => [String(tr.order.indexOf(x) + 1), n4(tr.temp[x]), tr.keepK[x] ? 'yes' : 'no']) };
      if (id === 'topp') {
        let c = 0; const cum = new Map(); for (const x of tr.order) if (tr.keepK[x]) { c += tr.rk[x]; cum.set(x, c); }
        return { kicker, title: tr.topp < 1 ? `Top-p, p = ${tr.topp}: ${pl.nP} left` : 'Top-p is off', color: C.orange,
          body: (tr.topp < 1 ? `<p>Walk down the ranking adding the shares r, and stop as soon as the sum reaches p. The tokens up to that point stay; together they hold ${pl.toppCum.toFixed(4)}. A confident model keeps few tokens, an unsure one many.</p>` + eq(`\\textstyle\\sum_{\\text{kept}} r_i=${T.n(pl.toppCum, 4)}\\ge p=${T.n(tr.topp, 2)}`) : '<p>p = 1 turns the filter off: every token left by top-k stays.</p>')
            + tb(['share r', 'running sum', 'kept'], x => [tr.keepK[x] ? n4(tr.rk[x]) : '–', cum.has(x) ? n4(cum.get(x)) : '–', tr.keepK[x] && tr.keepP[x] ? 'yes' : 'no']) };
      }
      if (id === 'minp') {
        const mx = Math.max(...tr.rp);
        return { kicker, title: tr.minp ? `Min-p = ${tr.minp}: ${pl.nKeep} left` : 'Min-p is off', color: C.orange,
          body: (tr.minp ? `<p>Drop every token whose share is below min-p times the largest share. The cut follows the model's confidence: when the top token is sure, few others survive.</p>` + eq(`r_i\\ge p_{\\min}\\cdot\\max_j r_j=${T.n(tr.minp, 2)}\\times ${T.n(mx, 4)}=${T.n(pl.minpCut, 4)}`) : '<p>Min-p = 0 turns the filter off.</p>')
            + tb(['share', 'kept'], x => [tr.keepK[x] && tr.keepP[x] ? n4(tr.rp[x]) : '–', tr.keep[x] ? 'yes' : 'no']) };
      }
      if (id === 'renorm') return { kicker, title: `${pl.nKeep} kept tokens, q adds up to 1`, color: C.green,
        body: `<p>The kept tokens hold ${pl.keptTemp.toFixed(4)} of the tempered probability. Dividing each kept share by that sum makes them add up to 1 again; removed tokens get q = 0.</p>`
          + eq(`q_i=\\frac{s_i}{\\sum_{j\\in S}s_j}=\\frac{${T.n(tr.temp[i], 4)}}{${T.n(pl.keptTemp, 4)}}=${T.n(tr.q[i], 4)}`) + eq(`\\textstyle\\sum_{j\\in S}q_j=${T.n(pl.bar.length ? pl.bar[pl.bar.length - 1].hi : 0, 4)}`)
          + tb(['after T', 'q'], x => [n4(tr.temp[x]), n4(tr.q[x])]) };
      if (id === 'sample') return { kicker, title: `u = ${s.u.toFixed(3)} picks ${chipL(i)}`, color: C.rose,
        body: '<p>Lay the kept tokens end to end, most likely first: each takes a segment as long as its q, so together they cover 0 to 1. This step\'s uniform random number u falls in one segment, and that token wins. So a token with share q wins with probability q. This is the inverse of the cumulative distribution function (CDF).</p>'
          + eq(`u=${T.n(s.u, 4)}\\in[${T.n(pl.pickSeg[0], 4)},\\ ${T.n(pl.pickSeg[1], 4)}),\\quad \\text{width}=${T.n(pl.pickSeg[1] - pl.pickSeg[0], 4)}=q_i`)
          + tb(['q', 'segment'], x => [n4(tr.q[x]), seg.has(x) ? `[${seg.get(x).lo.toFixed(3)}, ${seg.get(x).hi.toFixed(3)})` : 'removed']) };
      return { kicker, title: `${chipL(i)} joins the text`, color: C.gold,
        body: (m.greedy ? `<p>Greedy takes the largest probability after the penalty. No random number is used, so the same context always gives the same token.</p>` + eq(`w_t=\\arg\\max_i p_i'\\quad (p'=${T.n(tr.pen[i], 4)})`)
          : `<p>The token is added to the text and becomes part of the context of the next step. Its cost in bits says how surprising it was, under the rule and under the model.</p>` + eq(`-\\log_2 q=${T.n(s.bits, 3)}\\ \\text{bits}`))
          + eq(`-\\log_2 p_{\\text{model}}=${T.n(s.bitsRaw, 3)}\\ \\text{bits}`) };
    }

    /* ---------- Inspector ---------- */
    const eq = t => `<div class="pg-ieq">$$${t}$$</div>`;
    const tbl = (head, rows) => `<table class="lg-tbl"><tr>${head.map((x, i) => `<th${i ? ' style="text-align:right"' : ''}>${x}</th>`).join('')}</tr>${rows.map(r => `<tr>${r.map((x, i) => `<td${i ? ' class="n"' : ''}>${x}</td>`).join('')}</tr>`).join('')}</table>`;
    const IDLE = {
      tok: () => ({ kicker: 'Byte-pair encoding (BPE)', title: 'Build a vocabulary from the text itself',
        body: '<p>A language model reads tokens, not letters or words. Characters give a tiny vocabulary but long sequences; whole words give short sequences but a huge vocabulary, and any new word is unknown. <b>Subwords</b> sit in between: frequent words become one token, rare words are spelled with a few pieces, and nothing is ever unknown if every character is in the vocabulary.</p><p>BPE starts from the characters. At each step it counts every pair of adjacent tokens (inside words, weighted by how often the word occurs), merges the most frequent pair into one new token, and repeats. Ties go to the pair whose tokens have the smaller ids. A space is glued to the start of the next word, shown as ▁.</p>'
          + eq('\\text{count}(a,b)=\\sum_{\\text{words }w} n_w\\cdot\\#\\{i: s_i=a,\\ s_{i+1}=b\\}') + eq('(a^*,b^*)=\\arg\\max_{(a,b)}\\ \\text{count}(a,b)'),
        foot: 'Press Play or drag "Merges learned". Hover a token to light up every copy; click a pair, a merge, the chart or your sentence for the numbers.' }),
      lm: () => ({ kicker: 'n-gram language model', title: 'Count what follows each context',
        body: `<p>An n-gram model predicts the next token from the previous n − 1 tokens only, using counts from the training text. With n = 1 it ignores the context. Raw counts give zero probability to anything unseen, so the model is <b>smoothed</b>.</p><p><b>Add-k</b> pretends every token was seen k more times after every context. <b>Interpolated absolute discounting</b> subtracts d from each seen count and gives the freed probability to the next shorter context, down to the uniform 1/V.</p>`
          + eq('P_{\\text{add-}k}(w\\mid h)=\\frac{c(h,w)+k}{c(h)+kV}') + eq('P_{\\text{disc}}(w\\mid h)=\\frac{\\max(c(h,w)-d,0)}{c(h)}+\\frac{d\\,N_{1+}(h)}{c(h)}\\,P(w\\mid h\')')
          + '<p><b>Perplexity</b> measures how surprised the model is by text it never saw: it is 2 to the power of the average number of bits per token. A perplexity of 10 means the model is as unsure as a fair choice among 10 tokens.</p>' + eq('\\text{PP}=2^{-\\frac1N\\sum_{i=1}^{N}\\log_2 p(w_i\\mid h_i)}'),
        foot: `c(h, w): how often w follows the context h in the training text; c(h) = Σ_w c(h, w); N<sub>1+</sub>(h): how many different tokens follow h; V: the vocabulary size. Click a token in the held-out text to see the prediction for it.` }),
      dec: () => ({ kicker: 'Decoding', title: 'From a distribution to a text',
        body: '<p>The model gives a probability for every token; a decoding rule turns that into one choice, adds it to the text and repeats. Both settings use the same model, the same prompt and the same uniform random numbers u<sub>1</sub>, u<sub>2</sub>, …, so every difference comes from the rule. Sampling uses the inverse of the cumulative distribution function (CDF): lay the kept probabilities end to end from the most likely token down, and take the token whose segment holds u.</p>'
          + eq('\\text{greedy: } w_t=\\arg\\max_i p_i') + eq('\\text{beam: keep the } B \\text{ best prefixes by } \\textstyle\\sum_t \\log p(w_t\\mid w_{\\lt t})')
          + eq('\\text{penalty: } z_i\\leftarrow \\theta z_i \\ (z_i\\lt 0),\\ \\ z_i/\\theta\\ (z_i\\gt 0),\\ \\ z_i=\\log p_i') + eq('\\text{temperature: } q_i=\\frac{e^{z_i/T}}{\\sum_j e^{z_j/T}}')
          + eq('\\text{top-}k:\\ \\text{keep the } k \\text{ largest } q_i') + eq('\\text{top-}p:\\ \\text{keep the smallest top set with } \\textstyle\\sum q_i\\ge p') + eq('\\text{min-}p:\\ \\text{keep } q_i\\ge p_{\\min}\\cdot\\max_j q_j')
          + eq('\\text{sample: the first } i \\text{ (in rank order) with } F_i=\\textstyle\\sum_{r\\le i} q_r>u'),
        foot: 'The penalty applies to every token already in the prompt or the output. The filters run in the order top-k, top-p, min-p, each on the renormalized survivors of the one before. Click any generated token for the numbers of its step.' })
    };
    function explainTok(sel) {
      const C = PG.col(), j = st.j;
      if (sel.kind === 'tok') {
        const id = sel.id, tr = bpe.tree(id), steps = [], occ = bpe.words.reduce((s, w, i) => s + w.n * bpe.segAt(i, j).filter(t => t === id).length, 0);
        const walk = n => { if (!n.kids) return; steps.push(`${chip(n.id)} = ${chip(n.kids[0].id)} + ${chip(n.kids[1].id)} (merge ${n.merge + 1}, count ${bpe.merges[n.merge].n})`); n.kids.forEach(walk); };
        walk(tr);
        return { kicker: 'Token', title: `${chip(id)} · id ${id}`, color: C.purple,
          body: tr.kids ? `<p>This token was made by merge ${tr.merge + 1}. Read the merges below from the top: each one joined the two tokens of a frequent pair.</p>` : '<p>A base token: one character of the text. Every character in the text has a base id, so no text can contain an unknown symbol.</p>',
          steps: steps.length ? steps : null,
          rows: [['id', String(id)], ['characters', String(bpe.vocab[id].length)], ['copies in the text now', String(occ) + ' (all lit up)'], ['made at merge', tr.kids ? String(tr.merge + 1) : 'base character']] };
      }
      if (sel.kind === 'pair' || sel.kind === 'merge') {
        const m = sel.kind === 'merge' ? bpe.merges[sel.id] : null, a = m ? m.a : sel.a, b = m ? m.b : sel.b, jj = m ? sel.id : j;
        const con = bpe.contrib(jj, a, b), total = con.reduce((s, c) => s + c.total, 0), tab = bpe.pairsAt(jj), done = jj >= bpe.merges.length, isTop = !done && tab.length && tab[0].a === a && tab[0].b === b;
        const nid = isTop ? bpe.merges[jj].id : null, second = tab[1], best = tab[0];
        const pairTitle = `${chip(a)} + ${chip(b)} → <span class="lg-chip">${esc(vis(bpe.tok(a) + bpe.tok(b)))}</span>`;
        if (!total) return { kicker: `Pair at step ${jj}`, title: pairTitle, color: C.gold, body: `<p>After ${jj} merges this pair no longer occurs: its copies were merged, or taken apart by other merges. Pick a pair from the current table.</p>` };
        const why = isTop ? '' : done ? (best && best.n >= 2 ? '<p>Training stopped at the merge limit of this lab.</p>' : '<p>Training has stopped: no pair occurs twice any more, so another merge would save at most one token.</p>')
          : best && best.n === total ? `<p>It is tied with the top pair at ${total}; the top pair wins because its tokens have smaller ids. Merge ${jj + 1} takes that one.</p>` : `<p>Merge ${jj + 1} takes the top pair, which occurs ${best ? best.n : 0} times; this one waits until it is the most frequent.</p>`;
        const terms = con.slice(0, 5).map(c => `${c.n}\\cdot ${c.c}`).join('+') + (con.length > 5 ? '+\\dots' : '');
        return { kicker: m ? `Merge ${sel.id + 1}` : `Pair at step ${j}`, title: pairTitle, color: C.gold,
          body: `<p>The pair occurs ${total} times in ${con.length === 1 ? 'one word' : con.length + ' different words'}: each word adds its frequency times the number of places the pair sits in it.</p>` + eq(`\\text{count}=${terms}=${total}`)
            + (isTop ? `<p>It is the most frequent pair${second && second.n === total ? ` (tied with the next pair at ${total}; the smaller ids win)` : ''}, so merge ${jj + 1} replaces every copy with the new token id ${nid}. The text shrinks from ${bpe.tokensAt[jj]} to ${bpe.tokensAt[jj + 1]} tokens (${bpe.merges[jj].hits} copies merged${bpe.merges[jj].hits < total ? ': overlapping copies such as a + a + a merge only once' : ''}).</p>` : why)
            + tbl(['word', 'n · copies', '= adds'], con.slice(0, 10).map(c => [`<span class="lg-chip">${esc(vis(c.w))}</span>`, `${c.n} · ${c.c}`, String(c.total)])) + (con.length > 10 ? `<p class="pg-note">… and ${con.length - 10} more words.</p>` : ''),
          foot: 'Copies of the pair are outlined in the text.' };
      }
      if (sel.kind === 'chart') {
        const jj = sel.id, n = bpe.tokensAt[jj];
        return { kicker: 'Token counts', title: `After ${jj} merges`, color: C.blue,
          body: '<p>Each merge removes the merged copies from the token count and adds one token to the vocabulary. Early merges catch very frequent pairs, so the count drops fast; later merges catch rarer pairs. Click to jump to this step.</p>',
          rows: [['BPE tokens', String(n)], ['characters (character level)', String(bpe.nChars)], ['words and marks (word level)', String(bpe.nChunks)], ['BPE vocabulary', String(bpe.vsize[jj])], ['word vocabulary', String(bpe.nWordTypes)], ['characters per BPE token', (bpe.nChars / n).toFixed(2)]] };
      }
      if (sel.kind === 'own') {
        const e = ownEnc(), start = A.encode(bpe, st.sent, 0);
        const line = seqs => seqs.map(q => q.map(t => (t >= 0 ? chip(t) : `<span class="lg-chip lg-msg">${esc(bpe.tok(t))}?</span>`)).join('')).join(' ');
        const steps = [`Start from characters: ${line(start.seqs)} (${start.ids.length} tokens)`].concat(e.trace.map(x => { const g = bpe.merges[x.m]; return `Merge ${x.m + 1}: ${chip(g.a)} + ${chip(g.b)} → ${chip(g.id)} gives ${line(x.seqs)}`; }));
        return { kicker: 'Your sentence', title: `${e.ids.length} tokens after ${st.j} merges`, color: C.teal,
          body: `<p>The learned merges are applied one after another, in the order they were learned. Only the ${e.trace.length} merges that change something in your sentence are listed.${e.unknown ? ' Characters that never occur in the training text have no id: a byte-level tokenizer avoids this by starting from the 256 byte values.' : ''}</p>`,
          steps, foot: 'Merges never cross a word boundary: each word (with its leading space) is encoded on its own.' };
      }
      return null;
    }
    function probCard(hist, w, title, kicker, actual) {
      const C = PG.col(), j = lmJ(), lm = getLM(j, st.n), sm = smObj(), e = A.explainProb(lm, hist, w, sm), V0 = lm.V;
      const hs = hist.map(t => ltok(t)).join(''), ctxShown = e.h.map(t => ltok(t)).join('');
      let body = `<p>Context h = <span class="lg-chip">${esc(vis(ctxShown)) || '(none)'}</span> (the last ${e.h.length} token${e.h.length === 1 ? '' : 's'}), next token w = ${chipL(w)}.</p>`;
      if (e.type === 'addk') {
        body += eq(`P(w\\mid h)=\\frac{c(h,w)+k}{c(h)+kV}=\\frac{${e.c}+${T.n(e.k, 3)}}{${e.tot}+${T.n(e.k, 3)}\\cdot ${V0}}=${T.n(e.p, 4)}`);
        body += e.tot ? `<p>The context occurs ${e.tot} times in the training text and is followed by this token ${e.c} time${e.c === 1 ? '' : 's'}.${e.c === 0 ? ' Without smoothing this probability would be 0 and one such token would make the perplexity infinite.' : ''}</p>` : '<p>This context never occurs in the training text, so add-k gives every token the same probability 1/V. Discounting would fall back on a shorter context instead.</p>';
      } else {
        const top = e.levels[0];
        body += top.tot ? eq(`P=\\frac{\\max(${top.c}-${T.n(e.d, 2)},0)}{${top.tot}}+\\frac{${T.n(e.d, 2)}\\cdot ${top.types}}{${top.tot}}\\cdot ${T.n(top.lower, 4)}=${T.n(e.p, 4)}`) : eq(`P=P(w\\mid h')=${T.n(e.p, 4)}`);
        body += '<p>Read the table from the shortest context (bottom) up: each level keeps its discounted counts and passes the rest of its probability, λ, to the level below.</p>'
          + tbl(['context', 'c(h,w) / c(h)', 'λ', 'P'], e.levels.map(Lv => [`<span class="lg-chip">${esc(vis(Lv.h.map(t => ltok(t)).join(''))) || '∅'}</span>`, Lv.tot ? `${Lv.c} / ${Lv.tot}` : 'unseen', Lv.tot ? Lv.lambda.toFixed(3) : '1', Lv.p.toFixed(4)]).concat([['uniform 1/V', '', '', (1 / V0).toFixed(4)]]));
      }
      const bits = -Math.log2(e.p);
      body += eq(`-\\log_2 P=${T.n(bits, 3)}\\ \\text{bits}`);
      return { kicker, title, color: actual ? C.teal : C.blue, body, foot: hs.length > ctxShown.length ? `The model looks only at the last ${st.n - 1} token${st.n === 2 ? '' : 's'}; everything before is ignored.` : '' };
    }
    function explainLM(sel) {
      const C = PG.col(), j = lmJ(), cs = getCS(j);
      if (sel.kind === 'ho') {
        const i = sel.id; if (i < cs.split || i >= cs.seq.length) return null;
        const ev = getEval(j, st.n), b = -Math.log2(ev.held.p[i - cs.split]);
        const c = probCard(cs.seq.slice(Math.max(0, i - st.n + 1), i), cs.seq[i], `${chipL(cs.seq[i])} cost ${b.toFixed(2)} bits`, `Held-out token ${i - cs.split + 1} of ${cs.seq.length - cs.split}`, true);
        c.body += `<p>This token adds ${b.toFixed(2)} of the ${ev.held.bits.toFixed(1)} bits that set the held-out perplexity: 2<sup>${ev.held.bits.toFixed(1)} / ${ev.held.N}</sup> = ${F(ev.held.pp, 2)}.</p>`;
        return c;
      }
      if (sel.kind === 'cand') { const d = nextDist(); return probCard(d.hist, sel.id, `P(${chipL(sel.id)} | context) = ${d.p[sel.id].toFixed(4)}`, d.actual === sel.id ? 'The actual next token' : 'A candidate next token', d.actual === sel.id); }
      if (sel.kind === 'pp') {
        const n = sel.id, e = getEval(j, n);
        return { kicker: `Order n = ${n}`, title: `Perplexity ${F(e.held.pp, 2)} on held-out text`, color: C.orange,
          body: `<p>A longer context fits the training text better (blue line falls), but contexts get rarer, so on new text the model meets more unseen contexts (orange line). The gap between the lines is overfitting.</p>`
            + eq(`\\text{PP}_{\\text{held}}=2^{${T.n(e.held.bits, 1)}/${e.held.N}}=${T.n(e.held.pp, 2)}`) + eq(`\\text{PP}_{\\text{train}}=2^{${T.n(e.train.bits, 1)}/${e.train.N}}=${T.n(e.train.pp, 2)}`),
          rows: [['held-out bits per character', F(e.bpc, 3)], ['contexts seen in training', String(getLM(j, n).orders[n].size)], ['smoothing', st.sm === 'addk' ? `add-k, k = ${st.k}` : `discounting, d = ${st.d}`]],
          foot: 'Click to use this order.' };
      }
      return null;
    }
    function explainDec(sel) {
      const C = PG.col(), g = getGen(), r = g[sel.s];
      if (!r || sel.t >= r.ids.length) return null;
      const t = sel.t, tokId = r.ids[t];
      if (r.m === 'beam') {
        const b = r.beam, lev = b.levels[t], k = b.path[t], node = lev.kept[k];
        return { kicker: `Setting ${sel.s} · beam search · step ${t + 1}`, title: `${chipL(tokId)} log p = ${node.lp.toFixed(3)}`, color: C.purple,
          body: `<p>At this step every one of the ${t ? b.levels[t - 1].kept.length : 1} kept prefix${t && b.levels[t - 1].kept.length > 1 ? 'es' : ''} was extended by every token (${lev.nCand} candidates), and the ${lev.kept.length} with the highest total log probability survived. The returned text passes through kept prefix ${k + 1}.</p>`
            + eq(`\\text{score}=\\sum_{s\\le t}\\log p(w_s\\mid w_{\\lt s})=${T.n(node.score, 3)}`)
            + tbl(['kept prefix (last token)', 'log p', 'score'], lev.kept.map((n, kk) => [`${kk === k ? '<b>→</b> ' : ''}${chipL(n.tok)} from ${n.parent + 1}`, n.lp.toFixed(3), n.score.toFixed(3)]))
            + (lev.pruned.length ? `<p>Best cut candidate: ${chipL(lev.pruned[0].tok)} with score ${lev.pruned[0].score.toFixed(3)}.</p>` : ''),
          foot: 'Beam search scores with the raw model probabilities: no penalty, no temperature, no random numbers. A wider beam finds texts with a higher total probability, which are often dull and repetitive.' };
      }
      const s = r.steps[t], tr = s.tr, i = s.pick, ctxs = s.ctx.map(x => ltok(x)).join('');
      const seen = tr.zp[i] !== tr.z[i];
      const rows = tr.order.slice(0, 8).concat(tr.order.slice(0, 8).includes(i) ? [] : [i]);
      if (r.m === 'greedy') {
        return { kicker: `Setting ${sel.s} · greedy · step ${t + 1}`, title: `${chipL(i)} p = ${s.praw.toFixed(4)}`, color: C.gold,
          body: `<p>After <span class="lg-chip">${esc(vis(ctxs))}</span> the model's most likely token${tr.rep > 1 ? ' after the repetition penalty' : ''} is ${chipL(i)}. Greedy takes it every time: no random number is used.</p>`
            + (tr.rep > 1 ? eq(`z_i'=${seen ? `\\theta z_i=${T.n(tr.rep, 2)}\\times(${T.n(tr.z[i], 3)})` : 'z_i'}=${T.n(tr.zp[i], 3)},\\quad p_i'=${T.n(tr.pen[i], 4)}`) : '')
            + eq(`-\\log_2 p=${T.n(s.bitsRaw, 3)}\\ \\text{bits}`)
            + tbl(['token', 'model p', 'after penalty'], rows.map(x => [(x === i ? '<b>→</b> ' : '') + chipL(x), s.p[x].toFixed(4), tr.pen[x].toFixed(4)])),
          foot: tr.rep > 1 ? 'Tokens already in the text have their log probability multiplied by θ, which lowers them.' : 'Without a penalty, greedy decoding with a short context easily falls into a loop: the same context gives the same choice.' };
      }
      const pk = (s.walk || []).find(x => x.i === i) || { lo: 0, hi: 1 };
      const reason = x => (tr.keep[x] ? 'yes' : !tr.keepK[x] ? 'no (top-k)' : !tr.keepP[x] ? 'no (top-p)' : 'no (min-p)');
      const stepsList = [
        `Model: p = ${s.praw.toFixed(4)}, so z = log p = ${tr.z[i].toFixed(3)}.`,
        tr.rep > 1 ? (seen ? `Repetition penalty: the token is already in the text, z' = ${tr.rep} × ${tr.z[i].toFixed(3)} = ${tr.zp[i].toFixed(3)}.` : 'Repetition penalty: the token is not in the text yet, so z is unchanged.') : 'No repetition penalty.',
        `Temperature: q = e<sup>z'/T</sup> / Σ e<sup>z'/T</sup> with T = ${PG.fmt(tr.T, 2)} gives ${tr.temp[i].toFixed(4)}.`,
        `Filters keep ${tr.nKeep} of ${tr.q.length} tokens; this one ranks ${tr.order.indexOf(i) + 1}${tr.keepK[i] && tr.keepP[i] && tr.keepM[i] ? ' and is kept' : ''}.`,
        `Renormalized over the kept tokens: q = ${tr.q[i].toFixed(4)}.`,
        `Inverse CDF: u = ${s.u.toFixed(4)} falls in its segment [${pk.lo.toFixed(4)}, ${pk.hi.toFixed(4)}).`
      ];
      return { kicker: `Setting ${sel.s} · sampling · step ${t + 1}`, title: `${chipL(i)} picked by u = ${s.u.toFixed(3)}`, color: C.rose,
        body: `<p>After <span class="lg-chip">${esc(vis(ctxs))}</span>, the distribution passed through each transform, and the uniform number of step ${t + 1} chose the token. The other setting${st.dec[sel.s === 'A' ? 'B' : 'A'].m === 'sample' ? ' uses the same u here' : ' does not sample'}.</p>`
          + eq(`q_i=\\frac{e^{z_i'/T}}{\\sum_{j\\in S}e^{z_j'/T}}=${T.n(s.q, 4)}`) + eq(`-\\log_2 q=${T.n(s.bits, 3)}\\ \\text{bits},\\qquad -\\log_2 p_{\\text{model}}=${T.n(s.bitsRaw, 3)}\\ \\text{bits}`)
          + tbl(['token', 'p', 'after T', 'kept', 'q'], rows.map(x => [(x === i ? '<b>→</b> ' : '') + chipL(x), s.p[x].toFixed(3), tr.temp[x].toFixed(3), reason(x), tr.q[x].toFixed(3)])),
        steps: stepsList,
        mini: (cx, w, h) => {
          const X = v => 8 + (w - 16) * v, y = h * 0.42, bh = h * 0.28; let cum = 0;
          tr.order.filter(x => tr.keep[x]).forEach((x, rr) => { const lo = cum; cum += tr.q[x]; cx.fillStyle = PG.rgba(x === i ? C.gold : rr % 2 ? C.purple : C.teal, x === i ? 0.9 : 0.35); cx.fillRect(X(lo), y, Math.max(0.5, X(cum) - X(lo)), bh); });
          cx.strokeStyle = C.line; cx.strokeRect(X(0), y, X(1) - X(0), bh);
          cx.strokeStyle = C.rose; cx.lineWidth = 2.2; cx.beginPath(); cx.moveTo(X(s.u), y - 10); cx.lineTo(X(s.u), y + bh + 10); cx.stroke();
          PG.text(cx, 'cumulative q of the kept tokens, most likely first', 8, 12, { C, size: 10.5, color: C.ink2 });
          PG.text(cx, `u = ${s.u.toFixed(3)} → "${vis(ltok(i))}"`, Math.min(w - 70, Math.max(60, X(s.u))), y + bh + 20, { C, size: 11, bold: true, align: 'center', color: C.rose });
        } };
    }
    const insp = PG.inspector(L.insp, {
      same: (a, b) => a && b && a.kind === b.kind && a.id === b.id,
      idle: () => (mixOn() && bpe ? mixIdle() : IDLE[st.part]()),   // (the Inspector paints once before the text is trained)
      // in a mode only the diagram's boxes have cards, and none while a guess is open (the answer must not leak)
      explain: sel => (mixOn() && bpe ? (sel.kind === 'box' && !hiddenAns() && stageCard(sel.id)) || mixIdle() : explainAny(sel) || IDLE[st.part]()),
      onPin: () => { applyHL(); draw(); if (mixOn()) renderMix(); }
    });
    function explainAny(sel) {
        if (!bpe) return null;
        try {
          if (['tok', 'pair', 'merge', 'chart', 'own'].includes(sel.kind)) return st.part === 'tok' ? explainTok(sel) : null;
          if (['ho', 'cand', 'pp'].includes(sel.kind)) return st.part === 'lm' ? explainLM(sel) : null;
          if (sel.kind === 'gtok') return st.part === 'dec' ? explainDec(sel) : null;
        } catch (e) { return { title: 'Nothing to explain here', body: `<p>${esc(e.message)}</p>` }; }
        return null;
    }
    L.insp.classList.add('lg-ib');

    /* ---------- start ---------- */
    retrain();
    if (st.prompt == null) promptIn.input.value = defPrompt();
    st.shown = st.part === 'dec' && !mixOn() ? 0 : st.len;   // decoding opens on the prompt; Write reveals the tokens
    buildStage(); syncRail(); save(); insp.refresh();
    // a new size: re-fit the pages and the "+ n more" lists as well as the canvases
    const offR = PG.onResize(L.stage, () => { tokKey = ''; renderStage(); }), offT = PG.onTheme(() => draw());
    api.about(`<h2>How to use this lab</h2>
<ul><li><b>Pick a text</b> in the rail, or paste your own. The same text feeds all three parts: switch between them with the buttons at the top of the rail.</li>
<li><b>(a) Tokenizer.</b> Press Play to watch byte-pair encoding (BPE) learn merges, or drag "Merges learned". The gold row of the pair table is the next merge; the newest token is underlined in gold in the text. Hover a token to light up all its copies; click a pair, a merge, a point on the chart or your own sentence to see the counts behind it.</li>
<li><b>(b) Language model.</b> Choose characters or BPE tokens, the order n and the smoothing. The held-out text is shaded by how many bits each token cost the model; click a token to see the counts and the formula behind its probability, and the full next-token distribution as bars. The chart compares training and held-out perplexity for n = 1 to 4.</li>
<li><b>(c) Decoding.</b> Two settings, A and B, write from the same prompt with the same model and the same uniform random numbers. "The controls below change" picks Setting A (blue card) or Setting B (purple card). Click any generated token to see the distribution at that step after each transform, the cumulative bar and the u that picked it (or the beam tree for beam search). Write reveals the text one token at a time.</li>
<li><b>Modes.</b> The tabs above the lab pick a mode. "Classic" is the three parts above. The other modes take one decoding step apart, for the setting you are editing: <i>Detective</i> draws the step as a block diagram (context, model, repetition penalty, temperature, top-k, top-p, min-p, renormalizing, and the inverse of the cumulative distribution function (CDF) that turns u into a token), with a table of the most likely tokens at every stage and a bar where the kept probabilities add up to 1; <i>Storyteller</i> writes the text one token at a time and lights one box per step; <i>Guess first</i> asks you for the next token before showing the step, and keeps score. Click any box for its formula with the real numbers.</li>
<li><b>Your text.</b> Choose "Your own text" as the corpus and paste a text, or open a plain-text (.txt) file or drop it on the box. The text stays in this page: nothing is uploaded, and it is not saved in the link. Your prompt and your sentence work the same way.</li></ul>
<h2>Things to try</h2>
<ul><li><b>When does BPE stop helping?</b> In (a), play all merges on the nursery rhymes and watch the chart. How many merges does it take to halve the number of tokens, and how big is the vocabulary then compared with the word vocabulary?</li>
<li><b>Subwords for new words.</b> In (a), type a word that is not in the text (for example "unrabbitlike"). Which pieces does BPE use, and what happens to a letter that never occurs in the text?</li>
<li><b>Overfitting with n.</b> In (b), with characters and add-k, k = 0.1, click n = 1 to 4 on the chart. Training perplexity keeps falling; where does held-out perplexity turn up? Switch to discounting: does the turn go away?</li>
<li><b>Characters or tokens?</b> In (b), compare bits per character for characters (n = 4) and BPE tokens (n = 2, with 100 merges). Why is per-token perplexity the wrong number to compare?</li>
<li><b>Greedy loops.</b> In (c), Alice, characters, n = 3: setting A (greedy) repeats itself. Give A a repetition penalty of 2, then 3. The loop breaks for a while and comes back, or the text turns odd: why? (Look at which letters have already appeared.) Switch the model to BPE tokens with 100 merges and n = 2, and try again. Then make B beam search with width 5: is the most probable text a good text?</li>
<li><b>Same draws, different rules.</b> In (c), set B to sampling with T = 0.5, then T = 2, keeping the same random draws. Click the first token where A and B differ and compare the bars. Then try top-p = 0.5 and min-p = 0.2 on the high temperature.</li></ul>
<p>Everything is computed in your browser from the counts of the text: the BPE merges, the n-gram probabilities, the perplexities and every decoding rule are checked against independent Python and NumPy code. These are tiny models on a few kilobytes of text, so expect the output to be odd; the rules are the same ones large language models use.</p>`);
    return { destroy() { stopAll(); offs.splice(0).forEach(f => f()); offR(); offT(); insp.destroy(); modeBar.destroy(); clearTimeout(soonT); cancelAnimationFrame(rafT); } };
  });
})();
