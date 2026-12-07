/* Inside a GPT (#play-gpt): a small pretrained generative pre-trained transformer (GPT) running in the browser.
   Top: the prompt as byte-pair-encoding (BPE) tokens, one chip each, plus the tokens the model writes.
   Left: the model as a flow, for the selected token: embeddings, four blocks (layer norm, multi-head attention,
   add; layer norm, multilayer perceptron, add), the final layer norm and the logits. The residual stream runs down
   the left edge; its width is the length of the vector.
   Right: the attention of one head (heat map or tinted text with arcs) and the next-token probabilities with
   temperature, top-k and top-p. The Inspector explains anything you click, with the numbers of this forward pass.
   Weights: gpt-weights.js (loaded on demand); math: gpt-algo.js (tested against NumPy). */
(function () {
  'use strict';
  const A = window.PGA.gpt, TX = PG.tex, F = PG.fmt, esc = PG.esc, R = String.raw;
  const MAXGEN = 320, GEN_N = 32;   // at most MAXGEN tokens written after the prompt
  const PRESETS = [
    'Gradient descent moves the weights',
    'A neural network learns',
    'The attention weights of each head',
    'In this section you will',
    'Overfitting means that the model',
    'The learning rate is'
  ];
  const TOPK = [0, 1, 2, 3, 5, 10, 20, 40, 100];
  const PAL = ['blue', 'teal', 'orange', 'purple', 'gold', 'green', 'slate'];
  const headCol = (C, h) => [C.blue, C.orange, C.teal, C.purple][h % 4];
  const n3 = (x, d) => TX.n(x, d == null ? 3 : d);
  const pct = p => (p <= 0 ? '0' : p >= 0.9995 ? '100' : p >= 0.1 ? (100 * p).toFixed(1) : p >= 0.001 ? (100 * p).toFixed(2) : (100 * p).toExponential(0)) + '%';
  const vnorm = v => Math.sqrt(v.reduce((s, t) => s + t * t, 0));
  const ordinal = n => n + (n % 100 >= 11 && n % 100 <= 13 ? 'th' : ['th', 'st', 'nd', 'rd'][n % 10] || 'th');
  const show = s => s.replace(/ /g, '·');            // a dot marks a space inside a token
  const cut = (s, n) => (s.length > n ? s.slice(0, n - 1) + '…' : s);
  // the explain modes: [key, tab label, one line shown above the panel (and as the tab's tooltip)]
  const MODES = [
    ['classic', 'Classic', 'The model picture, the attention of one head and the next-token bars, with the Inspector.'],
    ['tour', 'Tour', 'Press Replay to follow the selected token through the model, one stage at a time. The stage lights up in the picture and the Inspector explains it with the numbers of this pass.'],
    ['block', 'Inside a block', 'One transformer block for the selected token, as a block diagram with its real numbers. Click any box for its math; choose the block above the diagram or in the rail.'],
    ['lens', 'Why this token', 'How the prediction forms with depth (the logit lens), and which sublayers push the chosen token ahead of its best rival. Click a row or a bar for its math.'],
    ['guess', 'Guess first', 'Which token will the model rank first? Pick one of its five favorites before the probabilities show.']
  ];
  const PANEL = new Set(['block', 'lens', 'guess']);   // modes with a panel that grows with its content (the page scrolls)

  // gpt-weights.js is not one of the four files app.js loads: add it once with a script tag
  function loadWeights() {
    if (window.PG_GPT_WEIGHTS) return Promise.resolve(window.PG_GPT_WEIGHTS);
    if (window.PG_GPT_LOADING) return window.PG_GPT_LOADING;
    window.PG_GPT_LOADING = new Promise((res, rej) => {
      const s = document.createElement('script');
      s.src = 'js/play/gpt-weights.js?v=' + (window.SITE_VERSION || '');
      s.onload = () => (window.PG_GPT_WEIGHTS ? res(window.PG_GPT_WEIGHTS) : rej(new Error('no weights')));
      s.onerror = () => { window.PG_GPT_LOADING = null; s.remove(); rej(new Error('weights failed to load')); };
      document.head.appendChild(s);
    });
    return window.PG_GPT_LOADING;
  }

  PG.register('gpt', function (body, api) {
    const L = PG.layout(body);
    let mx0 = MODES.some(x => x[0] === (api.params || {}).mx) ? api.params.mx : 'classic';
    const grow = PG.grow(body, { stick: !PANEL.has(mx0) });   // no scrolling inside the lab; panel modes let the page grow
    let dead = false, inst = null, onMode = v => { mx0 = v; grow.stick(!PANEL.has(v)); };   // a tab clicked while the weights load
    const modeBar = PG.modes(body, MODES, mx0, v => onMode(v));
    if (!document.getElementById('gpt-style')) {
      const s = document.createElement('style'); s.id = 'gpt-style';
      s.textContent = '.pg-stage.gp-stage{grid-template-columns:minmax(0,1.12fr) minmax(0,1fr);grid-template-rows:5.1em minmax(0,1fr) 14.2em;grid-template-areas:"strip strip" "flow att" "flow bars"}'
        + '.gp-stage .gp-strip{grid-area:strip}.gp-stage .gp-flow{grid-area:flow}.gp-stage .gp-att{grid-area:att}.gp-stage .gp-bars{grid-area:bars}.gp-stage .gp-wait{grid-area:1/1/-1/-1;align-self:center;justify-self:center}'
        // Tour: a bar of fixed height between the tokens and the pictures
        + '.pg-stage.gp-stage.gp-tourm{grid-template-rows:5.1em 2.5em minmax(0,1fr) 14.2em;grid-template-areas:"strip strip" "tour tour" "flow att" "flow bars"}.gp-stage .gp-tour{grid-area:tour}'
        + '.gp-tour{display:flex;align-items:center;gap:.4em;min-width:0;font-size:.9em}.gp-tour .btn{padding:.32em .7em;white-space:nowrap}.gp-tour [data-t=play]{min-width:5.6em}.gp-cap{flex:1;min-width:0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;color:var(--ink-2)}.gp-cap b{color:var(--ink)}'
        // panel modes: the tokens, then a panel that grows with its content
        + '.pg-stage.gp-stage.gp-panm{grid-template-columns:minmax(0,1fr);grid-template-rows:5.1em auto;grid-template-areas:"strip" "panel";align-content:start}.gp-stage .gp-panel{grid-area:panel}'
        + '.pg-stage.gp-stage:not(.gp-tourm) .gp-tour,.pg-stage.gp-stage:not(.gp-panm) .gp-panel,.pg-stage.gp-stage.gp-panm .pg-cv{display:none}'
        + '.gp-hint{margin:0 0 .45em;color:var(--ink-2);font-size:.95em;line-height:1.4}.gp-empty{color:var(--ink-2);padding:2em 1em;text-align:center}'
        + '.gp-line{display:flex;align-items:center;gap:.3em;white-space:nowrap;overflow:hidden;margin:.1em 0 .35em;font-size:.92em;color:var(--ink-2)}.gp-line>span{overflow:hidden;text-overflow:ellipsis;min-width:0}.gp-line b{color:var(--ink)}'
        + '.gp-line .btn{padding:.22em .62em;font:600 .92em var(--mono);white-space:pre}.gp-line .btn[aria-pressed=true]{background:var(--p-blue);border-color:var(--p-blue);color:var(--surface)}'
        + '.gp-line.gp-tg{flex-wrap:wrap;white-space:normal;align-content:flex-start;height:4.7em}'   // up to two rows of target buttons, fixed height
        + '.pg-verdict.gp-v{height:5.6em;overflow:hidden;font-weight:500}.pg-verdict.gp-v b{font-weight:700}.gp-gw{min-height:20em}'
        + '.gp-row{cursor:pointer}.gp-row>rect.bg{fill:transparent;stroke:none}.gp-row:hover>rect.bg{fill:color-mix(in srgb,var(--p-slate) 13%,transparent)}.gp-row.on>rect.bg{fill:color-mix(in srgb,var(--p-blue) 16%,transparent);stroke:var(--p-blue);stroke-width:1.5}'
        + '.gp-ah{fill:var(--ink-2);opacity:.75}.gp-st{cursor:pointer}.gp-st:hover>rect.bg{fill:color-mix(in srgb,var(--p-slate) 13%,transparent)}.gp-st>rect.bg{fill:transparent}.gp-st.on>rect.bg{fill:color-mix(in srgb,var(--p-blue) 16%,transparent)}'
        + '.gp-more{font:600 .72em var(--ui);color:var(--ink-2);background:var(--sunk);border:1px dashed var(--line);border-radius:5px;padding:.25em .45em;cursor:pointer;align-self:center}.gp-more:hover{color:var(--ink)}'
        + '.gp-strip{position:relative;min-height:0;border:1px solid var(--line);border-radius:8px;background:var(--surface);overflow:hidden;padding:.35em .4em;display:flex;flex-wrap:wrap;align-content:flex-start;gap:.22em}'
        + '.gp-chip{--c:var(--p-blue);font:600 .8em/1.05 var(--mono);display:inline-flex;flex-direction:column;align-items:center;gap:.1em;padding:.2em .32em .16em;border-radius:5px;border:1px solid color-mix(in srgb,var(--c) 60%,transparent);background:color-mix(in srgb,var(--c) 15%,var(--surface));color:var(--ink);cursor:pointer;white-space:pre;max-width:12em;overflow:hidden}'
        + '.gp-chip small{font:600 .7em var(--ui);color:var(--ink-2)}.gp-chip.gen{border-style:dashed;border-width:1.5px}.gp-chip.out{opacity:.4}.gp-chip.on{outline:2px solid var(--c);outline-offset:1px;background:color-mix(in srgb,var(--c) 32%,var(--surface))}'
        + '.gp-chip:focus-visible{outline:2px solid var(--p-blue);outline-offset:1px}.gp-chip.unk{--c:var(--p-rose)}.gp-sl{font:600 .72em var(--ui);color:var(--ink-2);align-self:center;padding:0 .3em}'
        + '.gp-pr{display:flex;flex-direction:column;gap:.25em;font:600 .82em var(--ui)}.gp-pr textarea{width:100%;box-sizing:border-box;height:5.4em;resize:none;font:500 1.02em/1.35 var(--read);padding:.35em .45em;border:1px solid var(--line);border-radius:6px;background:var(--surface);color:var(--ink)}'
        + '.gp-bs{display:flex;flex-wrap:wrap;gap:.18em;margin:.1em 0}.gp-bs code{font:600 .82em var(--mono);padding:.08em .3em;border-radius:4px;background:var(--surface);border:1px solid var(--line);white-space:pre}.gp-bs code.nw{border-color:var(--p-teal);background:color-mix(in srgb,var(--p-teal) 18%,var(--surface))}'
        + '.gp-bar{display:inline-block;height:.62em;background:var(--c);border-radius:2px;vertical-align:middle;margin-right:.35em}.gp-hi{color:var(--c);font-weight:700}.gp-cc .btn{padding:.38em .6em;font-size:.8em}.gp-warn{border-left:3px solid var(--p-gold);padding-left:.5em}'
        + '@media (max-width:760px){.pg-stage.gp-stage{grid-template-columns:minmax(0,1fr);grid-template-rows:6.6em 150vw 104vw 66vw;grid-template-areas:"strip" "flow" "att" "bars"}.pg-stage.gp-stage .pg-cv{min-height:0}'
        + '.pg-stage.gp-stage.gp-tourm{grid-template-rows:6.6em auto 150vw 104vw 66vw;grid-template-areas:"strip" "tour" "flow" "att" "bars"}.gp-tour{flex-wrap:wrap}.gp-cap{flex-basis:100%}'
        + '.pg-stage.gp-stage.gp-panm{grid-template-rows:6.6em auto;grid-template-areas:"strip" "panel"}.gp-gw{min-height:27em}.pg-verdict.gp-v{height:8.6em}.gp-line{flex-wrap:wrap;white-space:normal}.gp-line.gp-tg{height:7.2em}}';
      document.head.appendChild(s);
    }
    L.stage.classList.add('gp-stage');
    const wait = PG.el(L.stage, 'p', 'pg-note gp-wait', 'Loading the model…');
    const insp0 = PG.inspector(L.insp, { idle: () => ({ kicker: 'Inside a GPT', title: 'Loading the model…', body: '<p>The weights of the small GPT (about 1.2 MB) are on their way.</p>' }), explain: () => null });
    loadWeights().then(W => {
      if (dead) return;
      insp0.destroy(); wait.remove();
      inst = mount(L, api, A.load(W), { grow, modeBar, mx: mx0 });
      onMode = inst.setMode;
    }).catch(() => { if (!dead) wait.textContent = 'The model could not be loaded. Reload the page to try again.'; });
    return { destroy() { dead = true; insp0.destroy(); modeBar.destroy(); if (inst) inst.destroy(); } };
  });

  function mount(L, api, m, ui) {
    const P = api.params || {}, cfg = m.cfg, tk = m.tokenizer, info = m.info || {}, grow = ui.grow, modeBar = ui.modeBar;
    const pre0 = Math.max(0, Math.min(PRESETS.length - 1, Math.floor(+P.pre) || 0));
    const clamp = (v, a, b, d) => (isFinite(+v) && v !== '' && v != null ? Math.max(a, Math.min(b, +v)) : d);
    const st = {
      prompt: PRESETS[pre0], temp: clamp(P.t, 0, 2, 0.8), k: TOPK.includes(+P.k) ? +P.k : 40, p: clamp(P.tp, 0.05, 1, 0.95),
      l: Math.floor(clamp(P.l, 1, cfg.L, 1)) - 1, h: Math.floor(clamp(P.h, 1, cfg.H, 1)) - 1, view: P.v === 'text' ? 'text' : 'heat',
      seed: Math.floor(clamp(P.seed, 1, 9999, 1)),
      // the explain mode, the Tour's stage (−1: not started), the guess and the score, the token Why this token explains, the clicked box
      mx: ui.mx, rev: -1, guess: null, score: [0, 0], tgt: null, box: null
    };
    let ids = [], nPrompt = 0, focus = -1, f = null, dist = null, rng = PGM.rng(st.seed), passMs = 0, inRun = false, genLeft = 0;
    const hits = { flow: [], att: [], bars: [] };

    /* ---------- stage ---------- */
    const strip = PG.el(L.stage, 'div', 'gp-strip');
    strip.setAttribute('role', 'group'); strip.setAttribute('aria-label', 'The tokens of the prompt and of the generated text');
    const cvFlow = PG.canvas(L.stage, { label: 'The model for the selected token: embeddings, four transformer blocks, final layer norm and logits. Click any part to inspect it.', cls: 'gp-flow' });
    const cvAtt = PG.canvas(L.stage, { label: 'Attention weights of the selected block and head. Click a cell to see how it was computed.', cls: 'gp-att' });
    const cvBars = PG.canvas(L.stage, { label: 'The ten most likely next tokens with the current temperature, top-k and top-p. Arrow keys step through them.', cls: 'gp-bars' });
    // Tour: Play / Step / Reset and a one-line caption (fixed height)
    const tourBar = document.createElement('div'); tourBar.className = 'gp-tour';
    tourBar.setAttribute('role', 'group'); tourBar.setAttribute('aria-label', 'Tour of the model');
    tourBar.innerHTML = '<button type="button" class="btn primary" data-t="play"></button><button type="button" class="btn" data-t="back">‹ Step</button><button type="button" class="btn" data-t="fwd">Step ›</button><button type="button" class="btn" data-t="reset">Reset</button><span class="gp-cap" aria-live="polite"></span>';
    L.stage.insertBefore(tourBar, strip.nextSibling);
    tourBar.addEventListener('click', e => { const b = e.target.closest('[data-t]'); if (b) tour(b.dataset.t); });
    // the panel of Inside a block, Why this token and Guess first
    const panel = PG.dpanel(L.stage, { onBox: id => boxClick(id), onHover: id => insp.hover(id ? selOf(id) : null) });
    panel.classList.add('gp-panel');
    panel.addEventListener('click', e => {
      const t = e.target.closest('[data-blk],[data-tgt],[data-guess],[data-next]'); if (!t || !panel.contains(t)) return;
      if (t.dataset.blk != null) { st.l = +t.dataset.blk; segL.set(String(st.l + 1), true); st.box = null; save(); insp.pin(null); renderPanel(); draw(); return; }
      if (t.dataset.tgt != null) { st.tgt = +t.dataset.tgt; insp.pin(null); renderPanel(); insp.refresh(); return; }
      if (t.dataset.guess != null && st.guess == null && f) { const g = guessRound(); st.guess = +t.dataset.guess; st.score[1]++; if (st.guess === g.ans) st.score[0]++; renderPanel(); insp.refresh(); return; }
      if (t.dataset.next != null && f && !full()) { addToken(pickNext(false)); dirty = false; changed(true); }
    });

    /* ---------- rail ---------- */
    const gP = PG.ui.group(L.rail, 'Prompt', { lead: true });
    const prBox = PG.el(gP, 'div', 'gp-pr'), prId = PG.id('gp-pr');
    prBox.innerHTML = `<label for="${prId}">Type a prompt</label><textarea id="${prId}" maxlength="600" spellcheck="false" autocomplete="off"></textarea>`;
    const prEl = prBox.querySelector('textarea'); prEl.value = st.prompt;
    const preSel = PG.ui.select(gP, { label: 'Or start from', value: String(pre0), options: PRESETS.map((t, k) => [String(k), t]), onChange: v => { st.prompt = PRESETS[+v]; prEl.value = st.prompt; setPrompt(); } });
    const prNote = PG.ui.note(gP, '');
    PG.ui.note(gP, `<span class="gp-warn">A tiny model: ${m.nParams.toLocaleString()} parameters, trained only on the prose of these course notes. It imitates their style; its sentences are not facts.</span>`);
    let prT = 0;
    prEl.addEventListener('input', () => { clearTimeout(prT); prT = setTimeout(() => { st.prompt = prEl.value; setPrompt(); }, 180); });

    const gN = PG.ui.group(L.rail, 'Run · next token', { run: true });
    const sT = PG.ui.slider(gN, { label: 'Temperature T', min: 0, max: 2, step: 0.05, value: st.temp, fmt: v => (v === 0 ? '0 (greedy)' : v.toFixed(2)), onInput: v => { st.temp = v; redist(); } });
    const sK = PG.ui.slider(gN, { label: 'Top-k', min: 0, max: TOPK.length - 1, step: 1, value: st.k, map: v => TOPK[v], unmap: v => Math.max(0, TOPK.indexOf(v)), fmt: v => (v ? String(v) : 'off'), onInput: v => { st.k = v; redist(); } });
    const sP = PG.ui.slider(gN, { label: 'Top-p (nucleus)', min: 0.05, max: 1, step: 0.05, value: st.p, fmt: v => (v >= 1 ? 'off (1.00)' : v.toFixed(2)), onInput: v => { st.p = v; redist(); } });
    const runner = PG.runner(gN, {
      speeds: [['Slow', 0.06], ['Normal', 0.2], ['Fast', 1]], speed: 1, playLabel: 'Generate', stepLabel: 'Sample one',
      step: () => {
        if (!f) return false;
        if (runner && runner.playing()) { if (!inRun) { inRun = true; genLeft = GEN_N; } }
        else { addToken(pickNext(false)); return true; }
        if (genLeft <= 0 || full()) { inRun = false; return false; }
        addToken(pickNext(false)); genLeft--;
        if (genLeft <= 0 || full()) { inRun = false; return false; }
        return true;
      },
      reset: () => { inRun = false; setPrompt(true); },
      draw: () => { if (dirty) { dirty = false; changed(); } },
      toEnd: () => { const t0 = performance.now(); let k = 0; while (f && k < GEN_N && !full() && performance.now() - t0 < 1500) { addToken(pickNext(false)); k++; } inRun = false; },
      done: () => changed(true),
      visible: () => !!strip.offsetParent   // the token strip shows in every mode (the model picture does not)
    });
    const bGreedy = PG.ui.buttons(gN, [
      { label: 'Greedy', title: 'Add the single most likely token (temperature 0)', onClick: () => { if (!f || full()) return; runner.stop(); addToken(pickNext(true)); changed(true); } }
    ]);
    const met = PG.ui.metrics(gN, ['Tokens', 'Model sees', 'Entropy', 'Pass']);
    const genNote = PG.ui.note(gN, 'Generate writes ' + GEN_N + ' tokens one at a time; each token is drawn from the distribution in the bars. Reset goes back to the prompt.');
    const guessNote = PG.ui.note(gN, 'Guess first hides Sample one, Greedy and Generate, which would show the answer. “Next round” in the panel adds a token drawn with these settings.');

    const gV = PG.ui.group(L.rail, 'Look inside');
    const segL = PG.ui.seg(gV, { label: 'Block', value: String(st.l + 1), options: Array.from({ length: cfg.L }, (_, k) => [String(k + 1), String(k + 1)]), onChange: v => { st.l = +v - 1; st.box = null; save(); draw(); if (st.mx === 'block') { insp.pin(null); renderPanel(); } insp.refresh(); } });
    const segH = PG.ui.seg(gV, { label: 'Head', value: String(st.h + 1), options: Array.from({ length: cfg.H }, (_, k) => [String(k + 1), String(k + 1)]), onChange: v => { st.h = +v - 1; save(); draw(); insp.refresh(); } });
    const segView = PG.ui.seg(gV, { label: 'Attention picture', value: st.view, options: [['heat', 'Heat map'], ['text', 'Text and arcs']], onChange: v => { st.view = v; save(); draw(); } });
    PG.ui.note(gV, 'Click a token chip to follow it through the model. Arrow keys on the model picture move along the tokens (left, right) and the blocks (up, down).');
    const gC = PG.ui.group(L.rail, 'Explain', { cls: 'gp-cc' });
    PG.ui.buttons(gC, [['pipeline', 'The whole pipeline'], ['bpe', 'Tokens (BPE)'], ['attention', 'Attention'], ['mlp', 'MLP'], ['residual', 'Residual stream'], ['sampling', 'Sampling']].map(([k, t]) => ({ label: t, onClick: () => insp.toggle({ kind: 'concept', id: k }) })));

    /* ---------- model state ---------- */
    const full = () => ids.length - nPrompt >= MAXGEN;
    const winStart = () => Math.max(0, ids.length - cfg.T);
    function save() {
      // a typed prompt is not put in the link (it can be long or private): the button says so (Codex review, Dec 2026)
      const own = PRESETS.indexOf(st.prompt) < 0;
      if (api.share) api.share(own ? 'Copy settings link' : null, own ? 'The link keeps the settings and the mode. Your typed prompt is not in it: it stays in this browser.' : '');
      api.save({ pre: PRESETS.indexOf(st.prompt) > 0 ? PRESETS.indexOf(st.prompt) : '', t: st.temp === 0.8 ? '' : st.temp, k: st.k === 40 ? '' : st.k, tp: st.p === 0.95 ? '' : st.p, l: st.l ? st.l + 1 : '', h: st.h ? st.h + 1 : '', v: st.view === 'text' ? 'text' : '', seed: st.seed === 1 ? '' : st.seed, mx: st.mx === 'classic' ? '' : st.mx }); }
    function compute() {
      const w = ids.slice(winStart());
      const t0 = performance.now();
      f = w.length ? A.forward(m, w) : null;
      passMs = performance.now() - t0;
      if (f && (focus < 0 || focus >= f.n)) focus = f.n - 1;
      if (!f) focus = -1;
      st.guess = null;   // new tokens: a new question
      redist(true);
    }
    function redist(quiet) {
      dist = f ? A.distribution(A.logitsAt(f, focus), { temperature: st.temp, topK: st.k, topP: st.p }) : null;
      if (!quiet) { save(); draw(); metrics(); insp.refresh(); }
    }
    // the next token is always drawn at the last position (the bars may show another position: see drawBars)
    function pickNext(greedy) {
      const d = A.distribution(A.logitsAt(f, f.n - 1), greedy ? { temperature: 0 } : { temperature: st.temp, topK: st.k, topP: st.p });
      return A.sample(d, rng);
    }
    let dirty = false;
    function addToken(id) { stopTour(); ids.push(id); focus = -1; compute(); buildStrip(true); dirty = true; }
    function setPrompt(keepRun) {
      if (!keepRun) runner.stop();
      stopTour();
      // a trailing space would be a lone space token the model rarely saw before a word: the next token brings its own space
      const text = st.prompt.replace(/[ \t\r\n\f\v]+$/, '');
      ids = tk.encode(text); nPrompt = ids.length; focus = -1; rng = PGM.rng(st.seed); inRun = false;
      preSel.set(String(Math.max(0, PRESETS.indexOf(st.prompt))), true);
      compute(); buildStrip(true); save(); changed(true);
    }
    let lastRef = 0, refT = 0;
    function changed(force) {
      draw(); metrics(); renderPanel(); paintTour();
      const now = performance.now();
      clearTimeout(refT);
      if (force || !runner.playing() || now - lastRef > 600) { lastRef = now; insp.refresh(); }
      else refT = setTimeout(() => { lastRef = performance.now(); insp.refresh(); }, 650);
    }
    function metrics() {
      const n = f ? f.n : 0;
      met.set(String(ids.length), n + ' / ' + cfg.T, dist ? F(A.entropy(dist.final), 2) + ' nats' : '–', f ? passMs.toFixed(0) + ' ms' : '–');
      const gen = ids.length - nPrompt;
      prNote.innerHTML = !ids.length ? 'Type something: the model needs at least one token.'
        : `${nPrompt} token${nPrompt === 1 ? '' : 's'} in the prompt${gen ? `, ${gen} written by the model (dashed)` : ''}. ${ids.length > cfg.T ? `The model sees only the last ${cfg.T}; older tokens are faded.` : `The model sees up to ${cfg.T} tokens.`}`;
      runner.info(inRun ? `${GEN_N - genLeft} / ${GEN_N}` : full() ? `${MAXGEN} tokens written: Reset` : '');
    }
    function setFocus(i, pin) {
      if (!f) return;
      focus = Math.max(0, Math.min(f.n - 1, i)); redist(true);
      paintStrip(); draw(); metrics(); renderPanel(); paintTour();
      if (pin) insp.pin({ kind: 'tok', id: 'tok', k: winStart() + focus }); else insp.refresh();
    }

    /* ---------- token strip: no scrolling; it shows the chips that fit, with "‹ n earlier" and "n later ›" ---------- */
    function chipColor(id) { return id === 0 ? 'rose' : PAL[id % PAL.length]; }
    let stripFrom = -1, stripRange = [0, 0];   // stripFrom: the first chip shown (−1: show the newest); stripRange: [first, end) shown
    function buildStrip(toEnd) {
      const ws = winStart();
      if (toEnd) stripFrom = -1;
      strip.innerHTML = ids.length ? '<button type="button" class="gp-more" data-more="-1" hidden></button>' + ids.map((id, k) => `<button type="button" class="gp-chip${id === 0 ? ' unk' : ''}${k >= nPrompt ? ' gen' : ''}${k < ws ? ' out' : ''}" data-k="${k}" style="--c:var(--p-${chipColor(id)})" title="token ${id}${k < ws ? ' (outside the window)' : ', position ' + (k - ws)}">${esc(show(tk.strs[id]))}<small>${id}</small></button>`).join('') + '<button type="button" class="gp-more" data-more="1" hidden></button>'
        : '<span class="gp-sl">No tokens yet: type a prompt.</span>';
      fitStrip(); paintStrip();
    }
    // show chips [a, b) and the two "more" buttons; then trim to what fits the strip's fixed height
    function fitStrip() {
      const cs = strip.querySelectorAll('.gp-chip'), n = cs.length, mo = strip.querySelectorAll('.gp-more');
      if (!n) { stripRange = [0, 0]; return; }
      const showR = (a, b) => {
        for (let k = 0; k < n; k++) cs[k].hidden = k < a || k >= b;
        mo[0].hidden = a <= 0; mo[0].textContent = `‹ ${a} earlier`;
        mo[1].hidden = b >= n; mo[1].textContent = `${n - b} later ›`;
        stripRange = [a, b];
      };
      const fits = () => strip.scrollHeight <= strip.clientHeight + 1;
      showR(0, n);
      if (!strip.clientHeight || fits() || n < 2) return;   // not laid out yet (hidden), or everything fits
      if (stripFrom < 0 || stripFrom >= n) {        // the newest chips: the smallest a for which [a, n) fits
        let lo = 1, hi = n - 1;
        while (lo < hi) { const mid = (lo + hi) >> 1; showR(mid, n); if (fits()) hi = mid; else lo = mid + 1; }
        showR(lo, n);
      } else {                                      // from stripFrom: the largest b for which [stripFrom, b) fits
        const a = stripFrom;
        let lo = a + 1, hi = n;
        while (lo < hi) { const mid = (lo + hi + 1) >> 1; showR(a, mid); if (fits()) lo = mid; else hi = mid - 1; }
        showR(a, lo);
        if (lo >= n) { stripFrom = -1; fitStrip(); }   // reached the end: follow the newest again
      }
    }
    function paintStrip() {
      const ws = winStart(), on = focus >= 0 ? ws + focus : -1;
      // the selected chip is always shown
      if (on >= 0 && (on < stripRange[0] || on >= stripRange[1])) {
        stripFrom = -1; fitStrip();
        if (on < stripRange[0]) { stripFrom = Math.max(0, on - 1); fitStrip(); if (on >= stripRange[1]) { stripFrom = on; fitStrip(); } }
      }
      strip.querySelectorAll('.gp-chip').forEach(b => b.classList.toggle('on', +b.dataset.k === on));
    }
    strip.addEventListener('click', e => {
      const mb = e.target.closest('.gp-more');
      if (mb) {
        const [a, b] = stripRange, page = Math.max(1, b - a);
        stripFrom = mb.dataset.more === '-1' ? Math.max(0, a - page) : b;
        fitStrip(); strip.querySelectorAll('.gp-chip').forEach(c => c.classList.toggle('on', +c.dataset.k === winStart() + focus));
        return;
      }
      const b = e.target.closest('.gp-chip'); if (!b) return;
      const k = +b.dataset.k, ws = winStart();
      if (st.mx === 'guess') { insp.toggle({ kind: 'tok', id: 'tok' + k, k }); return; }   // the question is always about the last token
      if (k >= ws) { focus = k - ws; redist(true); paintStrip(); draw(); metrics(); renderPanel(); }
      if (st.mx === 'tour') { if (st.rev >= 0) tourShow(); else paintTour(); return; }
      insp.toggle({ kind: 'tok', id: 'tok' + k, k });
    });
    strip.addEventListener('mouseover', e => { const b = e.target.closest('.gp-chip'); if (b) insp.hover({ kind: 'tok', id: 'tok' + b.dataset.k, k: +b.dataset.k }); });
    strip.addEventListener('mouseleave', () => insp.hover(null));

    /* ---------- drawing helpers ---------- */
    function rr(ctx, x, y, w, h, r) { ctx.beginPath(); if (ctx.roundRect) ctx.roundRect(x, y, w, h, r); else ctx.rect(x, y, w, h); }
    // a vector as a small heat tile: rows x cols cells, orange positive, blue negative, scaled to its own largest entry
    function tile(ctx, C, x, y, w, h, v, rows) {
      const n = v.length, cols = Math.ceil(n / rows), cw = w / cols, ch = h / rows;
      let mx = 1e-9; for (let k = 0; k < n; k++) mx = Math.max(mx, Math.abs(v[k]));
      for (let k = 0; k < n; k++) {
        const t = v[k] / mx, a = Math.pow(Math.abs(t), 0.7);
        ctx.fillStyle = t >= 0 ? PG.mix(C.surface, C.orange, a) : PG.mix(C.surface, C.blue, a);
        ctx.fillRect(x + (k % cols) * cw, y + Math.floor(k / cols) * ch, cw + 0.4, ch + 0.4);
      }
      ctx.strokeStyle = C.line; ctx.lineWidth = 1; ctx.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1);
    }
    const inside = (p, r) => p.x >= r.x && p.x <= r.x + r.w && p.y >= r.y && p.y <= r.y + r.h;
    const hitAt = (list, p) => { for (let k = list.length - 1; k >= 0; k--) if (inside(p, list[k])) return list[k]; return null; };
    const isActive = s => { const a = insp && insp.active(); return !!(a && s && a.kind === s.kind && a.id === s.id); };
    let curC = null;
    function fitStr(ctx, s, w, size, mono) { const C = curC || PG.col(); ctx.font = `600 ${size}px ${mono ? C.mono : C.font}`; if (ctx.measureText(s).width <= w) return s; let t = s; while (t.length > 1 && ctx.measureText(t + '…').width > w) t = t.slice(0, -1); return t + '…'; }
    function fitAlt(ctx, list, w, size) { const C = curC || PG.col(); ctx.font = `600 ${size}px ${C.font}`; for (const t of list) if (ctx.measureText(t).width <= w) return t; return list[list.length - 1]; }
    const tokStr = i => show(tk.strs[f.ids[i]]);
    function empty(ctx, C, w, h, msg) { ctx.fillStyle = C.surface; ctx.fillRect(0, 0, w, h); PG.text(ctx, msg, w / 2, h / 2, { C, align: 'center', color: C.ink2, size: 13 }); }

    /* ---------- the model flow ---------- */
    function box(ctx, C, r, label, col, sel, o) {
      o = o || {};
      const on = isActive(sel);
      rr(ctx, r.x, r.y, r.w, r.h, 6); ctx.fillStyle = PG.rgba(col, on ? 0.26 : 0.1); ctx.fill();
      ctx.strokeStyle = col; ctx.lineWidth = on ? 2.4 : 1.2; ctx.stroke();
      if (label) PG.text(ctx, fitStr(ctx, label, r.w - 8, 10.5), r.x + 5, r.y + 8, { C, size: 10.5, bold: true, color: col });
      hits.flow.push({ x: r.x, y: r.y, w: r.w, h: r.h, sel });
    }
    // every head's attention matrix as an n x n image, rebuilt when the forward pass or the theme changes
    let thumbKey = null, thumbF = null, thumbImgs = null;
    function headThumbs(C) {
      const key = C.surface + C.sunk + C.blue + C.orange + C.teal + C.purple;
      if (thumbF === f && thumbKey === key) return thumbImgs;
      const n = f.n, bg = PG.rgb(C.surface), sk = PG.rgb(C.sunk);
      thumbImgs = f.layers.map(Lr => Lr.att.map((a, hh) => {
        const cv = document.createElement('canvas'); cv.width = n; cv.height = n;
        const cx = cv.getContext('2d'), img = cx.createImageData(n, n), D = img.data, hc = PG.rgb(headCol(C, hh));
        for (let q = 0; q < n; q++) for (let j = 0; j < n; j++) {
          const o = 4 * (q * n + j), t = j > q ? -1 : Math.pow(a[q * n + j], 0.6);
          for (let c = 0; c < 3; c++) D[o + c] = t < 0 ? sk[c] : Math.round(bg[c] + (hc[c] - bg[c]) * t);
          D[o + 3] = 255;
        }
        cx.putImageData(img, 0, 0); return cv;
      }));
      thumbF = f; thumbKey = key; return thumbImgs;
    }
    function drawFlow(C) {
      const c = cvFlow; if (!c.visible()) return;
      const { ctx, w, h } = c.fit();
      hits.flow = [];
      if (!f) { empty(ctx, C, w, h, 'Type a prompt to see the model work.'); return; }
      ctx.fillStyle = C.surface; ctx.fillRect(0, 0, w, h);
      const i = focus, NL = cfg.L, top = 24, rows = NL + 2, rh = (h - top - 4) / rows, rx = 15, xR = w - 44, x0 = 30, cw = xR - x0 - 4;
      PG.text(ctx, fitStr(ctx, `The model at token ${i}: “${tokStr(i)}”`, w - 16, 12), 8, 11, { C, bold: true, size: 12 });
      const res = A.explainResidual(f, i), mxN = Math.max(...res.map(s => s.norm));
      // the residual stream: a river down the left edge, its width the length of the vector at that depth
      const plus = [], thumbs = headThumbs(C);
      const yEmb = top + rh * 0.62;
      for (let l = 0; l < NL; l++) {
        const yb = top + (1 + l) * rh, lh = (rh - 18) / 2;
        plus.push({ y: yb + 16 + lh + 1, l, part: 'att' }, { y: yb + 16 + 2 * lh + 4, l, part: 'mlp' });
      }
      const yOut = top + (NL + 1) * rh + rh * 0.45;
      let yPrev = yEmb;
      res.forEach((s, k) => {
        const y1 = k === 0 ? yEmb : plus[k - 1].y;
        if (k > 0) { ctx.strokeStyle = PG.rgba(C.slate, 0.55); ctx.lineWidth = 2 + 9 * res[k - 1].norm / mxN; ctx.beginPath(); ctx.moveTo(rx, yPrev); ctx.lineTo(rx, y1); ctx.stroke(); }
        yPrev = y1;
      });
      ctx.strokeStyle = PG.rgba(C.slate, 0.55); ctx.lineWidth = 2 + 9 * res[res.length - 1].norm / mxN; ctx.beginPath(); ctx.moveTo(rx, yPrev); ctx.lineTo(rx, yOut); ctx.stroke();

      // embeddings
      const er = { y: top + 2, h: rh * 0.62 - 4 }, ew = (cw - 28) / 3;
      const eTok = Array.from(f.E.subarray(i * f.d, (i + 1) * f.d)), ePos = Array.from(f.P.subarray(i * f.d, (i + 1) * f.d)), eX = res[0].vec;
      [['token embedding', eTok, C.blue, 'tok'], ['position ' + i, ePos, C.gold, 'pos'], ['sum x⁰', eX, C.slate, 'sum']].forEach(([lab, v, col, part], k) => {
        const r = { x: x0 + k * (ew + 14), y: er.y, w: ew, h: er.h }, sel = { kind: 'emb', id: 'emb:' + part, part };
        box(ctx, C, r, lab, col, sel);
        tile(ctx, C, r.x + 5, r.y + 16, r.w - 10, Math.max(6, r.h - 21), v, 4);
        if (k < 2) PG.text(ctx, k ? '=' : '+', r.x + ew + 7, r.y + r.h / 2, { C, align: 'center', bold: true, size: 14, color: C.ink2 });
      });
      ctx.strokeStyle = C.slate; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(x0 + 2 * (ew + 14) + ew / 2, er.y + er.h); ctx.lineTo(x0 + 2 * (ew + 14) + ew / 2, yEmb + 3); ctx.lineTo(rx + 6, yEmb + 3); ctx.stroke();
      PG.text(ctx, '‖x‖ ' + F(res[0].norm, 1), w - 3, yEmb, { C, size: 9.5, color: C.ink2, align: 'right' });

      // blocks
      for (let l = 0; l < NL; l++) {
        const yb = top + (1 + l) * rh, lh = (rh - 18) / 2, Lr = f.layers[l], cur = l === st.l;
        if (cur) { ctx.fillStyle = PG.rgba(C.blue, C.dark ? 0.1 : 0.05); rr(ctx, x0 - 4, yb + 1, cw + 8, rh - 2, 8); ctx.fill(); }
        const bsel = { kind: 'block', id: 'block' + l, l };
        PG.text(ctx, `Block ${l + 1}`, x0, yb + 8, { C, bold: true, size: 11, color: cur ? C.blue : C.ink2 });
        hits.flow.push({ x: x0, y: yb, w: 60, h: 16, sel: bsel, block: l });
        const lanes = [
          { y: yb + 16, part: 'att' }, { y: yb + 16 + lh + 3, part: 'mlp' }
        ];
        lanes.forEach(({ y, part }, k) => {
          const lnW = Math.min(64, cw * 0.2), ln = { x: x0 + 8, y, w: lnW, h: lh - 2 }, sub = { x: ln.x + lnW + 12, y, w: cw - lnW - 26, h: lh - 2 };
          // branch out of the stream and back in
          ctx.strokeStyle = C.ink2; ctx.lineWidth = 1.1; ctx.beginPath(); ctx.moveTo(rx + 4, y + 7); ctx.lineTo(ln.x, y + 7); ctx.stroke();
          PG.arrow(ctx, ln.x + lnW, y + lh / 2 - 1, sub.x - 1, y + lh / 2 - 1, { color: C.ink2, lw: 1.1, head: 5 });
          const site = k ? 'ln2' : 'ln1', lnv = Array.from((k ? Lr.ln2 : Lr.ln1).Y.subarray(i * f.d, (i + 1) * f.d));
          box(ctx, C, ln, k ? 'LN₂' : 'LN₁', C.green, { kind: 'ln', id: `ln:${site}:${l}`, site, l });
          tile(ctx, C, ln.x + 4, ln.y + 15, ln.w - 8, Math.max(5, ln.h - 19), lnv, 4);
          const pl = plus[2 * l + k];
          ctx.strokeStyle = C.ink2; ctx.lineWidth = 1.1; ctx.beginPath(); ctx.moveTo(sub.x + sub.w, y + lh / 2 - 1); ctx.lineTo(sub.x + sub.w + 6, y + lh / 2 - 1); ctx.lineTo(sub.x + sub.w + 6, pl.y); ctx.lineTo(rx + 7, pl.y); ctx.stroke();
          if (!k) {
            box(ctx, C, sub, 'Attention · ' + cfg.H + ' heads', C.purple, { kind: 'attn', id: 'attn:' + l, l });
            const ts = Math.max(8, Math.min(sub.h - 18, (sub.w * 0.62 - 6 * (cfg.H - 1)) / cfg.H)), ty = sub.y + 15;
            for (let hh = 0; hh < cfg.H; hh++) {
              const tx = sub.x + 6 + hh * (ts + 6), hc = headCol(C, hh), hsel = { kind: 'head', id: `head:${l}:${hh}`, l, h: hh };
              ctx.save(); ctx.imageSmoothingEnabled = false; ctx.drawImage(thumbs[l][hh], tx, ty, ts, ts); ctx.restore();
              const on = (cur && hh === st.h) || isActive(hsel);
              ctx.strokeStyle = on ? hc : C.line; ctx.lineWidth = on ? 2.2 : 1; ctx.strokeRect(tx + 0.5, ty + 0.5, ts - 1, ts - 1);
              hits.flow.push({ x: tx, y: ty, w: ts, h: ts, sel: hsel, head: [l, hh] });
            }
            const ox = sub.x + 6 + cfg.H * (ts + 6) + 2;
            if (sub.x + sub.w - 6 - ox > 14) tile(ctx, C, ox, ty, sub.x + sub.w - 6 - ox, Math.max(6, sub.h - 19), Array.from(Lr.attOut.subarray(i * f.d, (i + 1) * f.d)), 4);
          } else {
            box(ctx, C, sub, `MLP · ${cfg.d} → ${cfg.F} → ${cfg.d}`, C.teal, { kind: 'mlp', id: 'mlp:' + l, l });
            const hw = (sub.w - 14) * 0.66;
            tile(ctx, C, sub.x + 5, sub.y + 15, hw, Math.max(6, sub.h - 19), Array.from(Lr.act.subarray(i * f.F, (i + 1) * f.F)), 4);
            tile(ctx, C, sub.x + 9 + hw, sub.y + 15, sub.w - hw - 14, Math.max(6, sub.h - 19), Array.from(Lr.mlpOut.subarray(i * f.d, (i + 1) * f.d)), 4);
          }
          // the add on the stream
          const psel = { kind: 'res', id: `res:${l}:${part}`, l, part }, on = isActive(psel);
          ctx.beginPath(); ctx.arc(rx, pl.y, 6.5, 0, 2 * Math.PI); ctx.fillStyle = on ? C.slate : C.surface; ctx.fill(); ctx.strokeStyle = C.slate; ctx.lineWidth = 1.6; ctx.stroke();
          ctx.beginPath(); ctx.moveTo(rx - 3.5, pl.y); ctx.lineTo(rx + 3.5, pl.y); ctx.moveTo(rx, pl.y - 3.5); ctx.lineTo(rx, pl.y + 3.5); ctx.strokeStyle = on ? C.surface : C.slate; ctx.lineWidth = 1.6; ctx.stroke();
          hits.flow.push({ x: rx - 9, y: pl.y - 9, w: 18, h: 18, sel: psel });
          PG.text(ctx, '‖x‖ ' + F(res[1 + 2 * l + k].norm, 1), w - 3, pl.y, { C, size: 9.5, color: C.ink2, align: 'right' });
        });
      }

      // output: final layer norm, logits, the most likely next token
      const yo = top + (NL + 1) * rh + 4, oh = rh * 0.62 - 6, lnW = Math.min(64, cw * 0.2);
      ctx.strokeStyle = C.ink2; ctx.lineWidth = 1.1; ctx.beginPath(); ctx.moveTo(rx, yOut); ctx.lineTo(x0 + 8, yOut); ctx.stroke();
      const lnr = { x: x0 + 8, y: yo, w: lnW, h: oh }, lgr = { x: lnr.x + lnW + 12, y: yo, w: cw - lnW - 26, h: oh };
      box(ctx, C, lnr, 'LN final', C.green, { kind: 'ln', id: 'ln:lnf', site: 'lnf', l: -1 });
      tile(ctx, C, lnr.x + 4, lnr.y + 15, lnr.w - 8, Math.max(5, lnr.h - 19), Array.from(f.lnf.Y.subarray(i * f.d, (i + 1) * f.d)), 4);
      PG.arrow(ctx, lnr.x + lnW, yo + oh / 2, lgr.x - 1, yo + oh / 2, { color: C.ink2, lw: 1.1, head: 5 });
      const top3 = dist.order.slice(0, 3);
      box(ctx, C, lgr, `Logits (${cfg.V}) → softmax`, C.orange, { kind: 'logit', id: 'logit:top', top: true });
      const bw = (lgr.w - 12) / 3;
      top3.forEach((id, k) => {
        const p = dist.final[id], bx = lgr.x + 6 + k * bw, by = lgr.y + 15, bh = Math.max(8, lgr.h - 19);
        ctx.fillStyle = PG.rgba(C.orange, 0.18); ctx.fillRect(bx, by, bw - 4, bh);
        ctx.fillStyle = PG.rgba(C.orange, 0.55); ctx.fillRect(bx, by, (bw - 4) * p, bh);
        PG.text(ctx, fitStr(ctx, show(tk.strs[id]) + ' ' + pct(p), bw - 8, 10, true), bx + 3, by + bh / 2, { C, size: 10, mono: true });
      });
      PG.text(ctx, 'width of the grey stream = ‖x‖', w - 6, h - 6, { C, size: 9.5, color: C.ink2, align: 'right', base: 'bottom' });
      // Tour: the stages not reached yet are faded
      if (st.mx === 'tour' && st.rev >= 0) {
        ctx.fillStyle = PG.rgba(C.surface, 0.74);
        hits.flow.forEach(t => { if (tourIdx(t.sel) > st.rev) ctx.fillRect(t.x - 2, t.y - 2, t.w + 4, t.h + 4); });
      }
    }

    /* ---------- attention view ---------- */
    function drawAtt(C) {
      const c = cvAtt; if (!c.visible()) return;
      const { ctx, w, h } = c.fit();
      hits.att = [];
      if (!f) { empty(ctx, C, w, h, 'Attention appears here.'); return; }
      ctx.fillStyle = C.surface; ctx.fillRect(0, 0, w, h);
      const l = st.l, hh = st.h, hc = headCol(C, hh), n = f.n, a = f.layers[l].att[hh], i = focus, hs = A.headStats(f)[l][hh];
      PG.text(ctx, `Block ${l + 1} · head ${hh + 1}`, 8, 11, { C, bold: true, size: 12, color: hc });
      PG.text(ctx, fitStr(ctx, headLabel(hs), w - 120, 10.5), w - 8, 11, { C, size: 10.5, color: C.ink2, align: 'right' });
      hits.att.push({ x: 0, y: 0, w: 110, h: 20, sel: { kind: 'head', id: `head:${l}:${hh}`, l, h: hh } });
      // q, k, v of the selected token in this head
      const dk = f.dk, o = hh * dk, qy = 24, qw = (w - 16 - 2 * 8) / 3;
      [['q', f.layers[l].Q, hc], ['k', f.layers[l].K, C.slate], ['v', f.layers[l].V, C.teal]].forEach(([nm, M, col], k) => {
        const x = 8 + k * (qw + 8), sel = { kind: 'qkv', id: 'qkv:' + nm, which: nm }, on = isActive(sel);
        PG.text(ctx, nm + '_' + i, x, qy + 7, { C, size: 10.5, bold: true, color: col, mono: true });
        tile(ctx, C, x + 26, qy, qw - 26, 14, Array.from(M.subarray(i * f.d + o, i * f.d + o + dk)), 2);
        if (on) { ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.strokeRect(x + 25, qy - 1, qw - 24, 16); }
        hits.att.push({ x, y: qy - 2, w: qw, h: 18, sel });
      });
      const y0 = qy + 24;
      if (st.view === 'text') { drawAttText(ctx, C, w, h, y0, a, n, i, hc, l, hh); return; }
      const lab = n <= 24 ? Math.min(58, w * 0.18) : 0, s = Math.max(40, Math.min(w - lab - 14, h - y0 - 20)), cs = s / n, x0 = lab + (w - lab - s) / 2;
      const hv = insp.active(), hcell = hv && hv.kind === 'cell' && hv.l === l && hv.h === hh ? hv : null;
      for (let q = 0; q < n; q++) for (let j = 0; j < n; j++) {
        const x = x0 + j * cs, y = y0 + q * cs;
        if (j > q) { ctx.fillStyle = C.sunk; ctx.fillRect(x, y, cs + 0.3, cs + 0.3); continue; }
        ctx.fillStyle = PG.mix(C.surface, hc, Math.pow(a[q * n + j], 0.6)); ctx.fillRect(x, y, cs + 0.3, cs + 0.3);
      }
      ctx.strokeStyle = C.line; ctx.lineWidth = 1; ctx.strokeRect(x0 + 0.5, y0 + 0.5, s - 1, s - 1);
      ctx.strokeStyle = C.ink; ctx.lineWidth = 1.6; ctx.strokeRect(x0, y0 + i * cs, (i + 1) * cs, cs);
      if (hcell && hcell.j <= hcell.i) { ctx.strokeStyle = C.ink; ctx.lineWidth = 2.2; ctx.strokeRect(x0 + hcell.j * cs - 1, y0 + hcell.i * cs - 1, cs + 2, cs + 2); }
      if (lab) for (let q = 0; q < n; q++) PG.text(ctx, fitStr(ctx, tokStr(q), lab - 6, Math.min(11, cs * 0.8), true), x0 - 4, y0 + (q + 0.5) * cs, { C, size: Math.min(11, cs * 0.8), mono: true, align: 'right', color: q === i ? C.ink : C.ink2 });
      PG.text(ctx, fitAlt(ctx, ['rows: queries (each token) · columns: keys it may look at · grey: masked future', 'rows: queries · columns: keys · grey: masked future', 'rows: queries · columns: keys'], w - 10, 9.5), w / 2, Math.min(h - 7, y0 + s + 11), { C, size: 9.5, color: C.ink2, align: 'center' });
      hits.att.push({ x: x0, y: y0, w: s, h: s, grid: { x0, y0, cs, n } });
    }
    function drawAttText(ctx, C, w, h, y0, a, n, i, hc, l, hh) {
      // the prompt as wrapped text; each token tinted by how much the selected token attends to it
      const size = n > 40 ? 12 : 13.5, lh = size + 13, pad = 10;
      ctx.font = `600 ${size}px ${C.mono}`;
      let x = pad, y = y0 + 34;
      const pos = [];
      for (let j = 0; j < n; j++) {
        const s = tk.strs[f.ids[j]].replace(/ /g, '\u00a0'), tw = ctx.measureText(s).width + 4;
        if (x + tw > w - pad && x > pad) { x = pad; y += lh; }
        pos.push({ x, y, w: tw });
        x += tw + 2;
      }
      const shift = Math.max(0, pos[i].y + lh / 2 - (h - 8)); // long text: scroll up so the selected token stays visible
      const row = Array.from(a.subarray(i * n, (i + 1) * n));
      pos.forEach((p, j) => {
        const yy = p.y - shift; if (yy < y0 + 12) return;
        if (j <= i) { ctx.fillStyle = PG.mix(C.surface, hc, Math.pow(row[j], 0.6)); rr(ctx, p.x, yy - size / 2 - 4, p.w, size + 8, 4); ctx.fill(); }
        PG.text(ctx, tk.strs[f.ids[j]].replace(/ /g, '\u00a0'), p.x + 2, yy, { C, size, mono: true, color: j > i ? PG.rgba(C.ink2, 0.5) : C.ink });
        if (j === i) { ctx.strokeStyle = C.ink; ctx.lineWidth = 1.8; rr(ctx, p.x - 1, yy - size / 2 - 5, p.w + 2, size + 10, 5); ctx.stroke(); }
        if (j <= i) hits.att.push({ x: p.x, y: yy - size / 2 - 4, w: p.w, h: size + 8, sel: { kind: 'cell', id: `cell:${l}:${hh}:${i}:${j}`, l, h: hh, i, j } });
      });
      // arcs from the selected token to the five keys it attends to most
      const top = row.slice(0, i + 1).map((v, j) => [v, j]).sort((p, q) => q[0] - p[0]).slice(0, 5);
      const pi = pos[i];
      top.forEach(([v, j]) => {
        if (j === i || v < 0.02) return;
        const pj = pos[j], xa = pi.x + pi.w / 2, ya = pi.y - shift - size / 2 - 5, xb = pj.x + pj.w / 2, yb = pj.y - shift - size / 2 - 5;
        if (ya < y0 + 8 || yb < y0 + 8) return;
        const lift = 14 + Math.min(60, Math.abs(xa - xb) * 0.25 + Math.abs(ya - yb) * 0.3);
        ctx.strokeStyle = PG.rgba(hc, 0.35 + 0.65 * v); ctx.lineWidth = 1 + 5 * v;
        ctx.beginPath(); ctx.moveTo(xa, ya); ctx.quadraticCurveTo((xa + xb) / 2, Math.min(ya, yb) - lift, xb, yb); ctx.stroke();
      });
      const ts = fitStr(ctx, show(tk.strs[f.ids[i]]), 90, 10, true);
      PG.text(ctx, fitAlt(ctx, [`Tint: attention from “${ts}” (outlined) · arcs: its top keys`, `Tint: attention from “${ts}” · arcs: top keys`, 'Tint: attention weight'], w - 14, 10), 8, y0 + 6, { C, size: 10, color: C.ink2 });
    }
    function headLabel(s) {
      if (s.prev > 0.5) return `mostly the previous token (${pct(s.prev)})`;
      if (s.first > 0.5) return `mostly the first token (${pct(s.first)})`;
      if (s.self > 0.5) return `mostly itself (${pct(s.self)})`;
      return `spread out (mean entropy ${F(s.entropy, 2)} nats)`;
    }

    /* ---------- next-token bars ---------- */
    function drawBars(C) {
      const c = cvBars; if (!c.visible()) return;
      const { ctx, w, h } = c.fit();
      hits.bars = [];
      if (!f || !dist) { empty(ctx, C, w, h, 'Next-token probabilities appear here.'); return; }
      ctx.fillStyle = C.surface; ctx.fillRect(0, 0, w, h);
      const last = focus === f.n - 1, actual = !last ? f.ids[focus + 1] : -1;
      const head = last ? `Next token after “${tokStr(focus)}”` : `After token ${focus} (“${tokStr(focus)}”) the text goes on with “${show(tk.strs[actual])}”`;
      PG.text(ctx, fitStr(ctx, head, w - 16, 11.5), 8, 10, { C, bold: true, size: 11.5 });
      const N = 10, top = 22, rh = (h - top - 14) / N, lw = Math.min(96, w * 0.3), bx = lw + 8, bw = w - bx - 62;
      const list = dist.order.slice(0, N);
      if (actual >= 0 && !list.includes(actual)) list[N - 1] = actual;
      const mx = Math.max(dist.probsT[list[0]], dist.final[list[0]], 1e-9);
      list.forEach((id, r) => {
        const y = top + r * rh, kept = dist.kept[id], pT = dist.probsT[id], pf = dist.final[id], sel = { kind: 'logit', id: 'logit:' + id, tok: id }, on = isActive(sel);
        if (on) { ctx.fillStyle = PG.rgba(C.orange, 0.12); ctx.fillRect(0, y, w, rh); }
        PG.text(ctx, fitStr(ctx, show(tk.strs[id]), lw - 4, 11, true), lw, y + rh / 2, { C, size: 11, mono: true, align: 'right', color: kept ? C.ink : C.ink2, bold: id === actual });
        const bh = Math.max(4, rh - 5);
        ctx.strokeStyle = PG.rgba(C.ink2, 0.55); ctx.lineWidth = 1; ctx.setLineDash([3, 2]); ctx.strokeRect(bx + 0.5, y + 2.5, Math.max(1, bw * pT / mx), bh - 1); ctx.setLineDash([]);
        if (kept) { ctx.fillStyle = C.orange; ctx.fillRect(bx, y + 2, bw * pf / mx, bh); }
        const txt = kept ? pct(pf) : dist.greedy ? 'not the top' : !dist.keepK[id] ? 'cut: top-k' : 'cut: top-p';
        PG.text(ctx, txt, Math.min(w - 4, bx + Math.max(bw * Math.max(pf, pT) / mx, 0) + 4), y + rh / 2, { C, size: 10, color: kept ? C.ink : C.ink2, mono: kept });
        if (id === actual) PG.text(ctx, '◂ actual', w - 4, y + rh / 2, { C, size: 9.5, color: C.green, align: 'right', bold: true });
        hits.bars.push({ x: 0, y, w, h: rh, sel });
      });
      PG.text(ctx, fitAlt(ctx, [`solid: after T, top-k and top-p (${dist.nKept} token${dist.nKept === 1 ? '' : 's'} kept) · dashed: softmax at T before the cuts`, `solid: after the cuts (${dist.nKept} kept) · dashed: before`, `${dist.nKept} kept`], w - 14, 9.5), 8, h - 5, { C, size: 9.5, color: C.ink2, base: 'bottom' });
    }

    function draw() { const C = (curC = PG.col()); drawFlow(C); drawAtt(C); drawBars(C); }
    let dsoon = 0; const drawSoon = () => { if (!dsoon) dsoon = requestAnimationFrame(() => { dsoon = 0; draw(); }); };

    /* ---------- pointer and keys ---------- */
    function flowHit(p) { return hitAt(hits.flow, p); }
    const offFlow = PG.pointer(cvFlow.el, {
      click: p => {
        const t = flowHit(p); if (!t) return;
        if (st.mx === 'tour') {
          const k = tourIdx(t.sel);
          if (k >= 0) { if (t.head) { st.h = t.head[1]; segH.set(String(st.h + 1), true); save(); } stopTour(); st.rev = k; tourShow(); return; }
        }
        if (t.head) { st.l = t.head[0]; st.h = t.head[1]; segL.set(String(st.l + 1), true); segH.set(String(st.h + 1), true); save(); }
        const bl = t.block != null ? t.block : t.sel && t.sel.l >= 0 && t.sel.kind !== 'head' ? t.sel.l : null;
        if (bl != null && bl !== st.l) { st.l = bl; segL.set(String(st.l + 1), true); save(); }
        insp.toggle(t.sel); draw();
      },
      hover: p => { const t = flowHit(p); cvFlow.el.style.cursor = t ? 'pointer' : 'default'; insp.hover(t ? t.sel : null); drawSoon(); },
      leave: () => { insp.hover(null); drawSoon(); }
    });
    cvFlow.el.addEventListener('keydown', e => {
      if (!f) return;
      if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') { e.preventDefault(); setFocus(focus + (e.key === 'ArrowRight' ? 1 : -1)); }
      else if (e.key === 'ArrowUp' || e.key === 'ArrowDown') { e.preventDefault(); st.l = (st.l + (e.key === 'ArrowDown' ? 1 : -1) + cfg.L) % cfg.L; segL.set(String(st.l + 1), true); save(); draw(); insp.refresh(); }
      else if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); insp.toggle({ kind: 'block', id: 'block' + st.l, l: st.l }); draw(); }
    });
    function attHit(p) {
      const t = hitAt(hits.att, p); if (!t) return null;
      if (t.grid) { const g = t.grid, j = Math.floor((p.x - g.x0) / g.cs), q = Math.floor((p.y - g.y0) / g.cs); if (j < 0 || q < 0 || j >= g.n || q >= g.n) return null; return { kind: 'cell', id: `cell:${st.l}:${st.h}:${q}:${j}`, l: st.l, h: st.h, i: q, j }; }
      return t.sel;
    }
    const offAtt = PG.pointer(cvAtt.el, {
      click: p => { const s = attHit(p); if (!s) return; if (s.kind === 'cell' && s.i !== focus && s.j <= s.i) { focus = s.i; redist(true); paintStrip(); } insp.toggle(s); draw(); metrics(); },
      hover: p => { const s = attHit(p); cvAtt.el.style.cursor = s ? 'pointer' : 'default'; insp.hover(s); drawSoon(); },
      leave: () => { insp.hover(null); drawSoon(); }
    });
    cvAtt.el.addEventListener('keydown', e => {
      if (!f) return;
      const d = { ArrowLeft: [0, -1], ArrowRight: [0, 1], ArrowUp: [-1, 0], ArrowDown: [1, 0] }[e.key], s = insp.pinned, n = f.n;
      if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); insp.pin({ kind: 'cell', id: `cell:${st.l}:${st.h}:${focus}:${focus}`, l: st.l, h: st.h, i: focus, j: focus }); draw(); return; }
      if (!d) return;
      e.preventDefault();
      const c0 = s && s.kind === 'cell' ? s : { i: focus, j: focus }, i = Math.max(0, Math.min(n - 1, c0.i + d[0])), j = Math.max(0, Math.min(i, c0.j + d[1]));
      focus = i; redist(true); paintStrip();
      insp.pin({ kind: 'cell', id: `cell:${st.l}:${st.h}:${i}:${j}`, l: st.l, h: st.h, i, j }); draw(); metrics();
    });
    // keyboard: the arrow keys walk the ten bars (each one pinned in the Inspector), Enter pins the first or the current one
    cvBars.el.addEventListener('keydown', e => {
      const B = hits.bars || [], d = { ArrowUp: -1, ArrowLeft: -1, ArrowDown: 1, ArrowRight: 1 }[e.key];
      if (!B.length || (!d && e.key !== 'Enter' && e.key !== ' ')) return;
      e.preventDefault();
      const k = B.findIndex(t => insp.pinned && t.sel.id === insp.pinned.id);
      insp.pin(B[!d ? Math.max(0, k) : k < 0 ? (d > 0 ? 0 : B.length - 1) : (k + d + B.length) % B.length].sel); drawBars(PG.col());
    });
    const offBars = PG.pointer(cvBars.el, {
      click: p => { const t = hitAt(hits.bars, p); if (t) { insp.toggle(t.sel); drawBars(PG.col()); } },
      hover: p => { const t = hitAt(hits.bars, p); cvBars.el.style.cursor = t ? 'pointer' : 'default'; insp.hover(t ? t.sel : null); drawSoon(); },
      leave: () => { insp.hover(null); drawSoon(); }
    });

    /* ---------- Tour: the selected token through the model, one stage at a time ---------- */
    // the stages are the selections the model picture already uses, so pinning one lights it there; 'tok' follows the focus
    const TOUR = [{ kind: 'tok', id: 'tok', cur: true }, { kind: 'emb', id: 'emb:sum', part: 'sum' }];
    for (let l = 0; l < cfg.L; l++) TOUR.push({ kind: 'ln', id: `ln:ln1:${l}`, site: 'ln1', l }, { kind: 'attn', id: 'attn:' + l, l }, { kind: 'res', id: `res:${l}:att`, l, part: 'att' }, { kind: 'ln', id: `ln:ln2:${l}`, site: 'ln2', l }, { kind: 'mlp', id: 'mlp:' + l, l }, { kind: 'res', id: `res:${l}:mlp`, l, part: 'mlp' });
    TOUR.push({ kind: 'ln', id: 'ln:lnf', site: 'lnf', l: -1 }, { kind: 'logit', id: 'logit:top', top: true }, { kind: 'concept', id: 'sampling' });
    function tourIdx(sel) {
      if (!sel) return -1;
      const id = sel.kind === 'emb' ? 'emb:sum' : sel.kind === 'head' ? 'attn:' + sel.l : sel.kind === 'block' ? `ln:ln1:${sel.l}` : sel.kind === 'logit' ? 'logit:top' : sel.id;
      return TOUR.findIndex(t => t.id === id);
    }
    function stageName(s) {
      const B = s.l >= 0 ? `Block ${s.l + 1} · ` : '';
      if (s.kind === 'tok') return 'the token';
      if (s.kind === 'emb') return 'token embedding + position embedding';
      if (s.kind === 'ln') return s.site === 'lnf' ? 'the final layer norm' : B + `layer norm ${s.site === 'ln1' ? 1 : 2}`;
      if (s.kind === 'attn') return B + `attention, ${cfg.H} heads`;
      if (s.kind === 'mlp') return B + 'multilayer perceptron (MLP)';
      if (s.kind === 'res') return B + (s.part === 'att' ? 'add the attention output to the stream' : 'add the MLP output to the stream');
      if (s.kind === 'logit') return 'logits: compare with every token embedding';
      return 'softmax and sampling';
    }
    let tourT = 0;
    function stopTour() { if (tourT) { clearInterval(tourT); tourT = 0; } paintTour(); }
    function paintTour() {
      if (st.mx !== 'tour') return;
      const N = TOUR.length, b = tourBar.querySelector('[data-t=play]'), cap = tourBar.querySelector('.gp-cap');
      b.innerHTML = tourT ? '<span aria-hidden="true">❚❚</span> Pause' : st.rev >= N - 1 ? '<span aria-hidden="true">↺</span> Replay' : '<span aria-hidden="true">▶</span> Replay';
      const tt = f ? `token ${focus} (“${esc(cut(tokStr(focus), 14))}”)` : '';
      cap.innerHTML = !f ? 'Type a prompt first.' : st.rev < 0 ? `Press Replay to follow ${tt} through the model: ${N} stages, about one a second.` : `<b>Stage ${st.rev + 1} of ${N}</b> · ${stageName(TOUR[st.rev])} · ${tt}`;
    }
    function tourShow() {
      if (st.rev >= 0) {
        const s = TOUR[st.rev];
        if (s.l != null && s.l >= 0 && s.l !== st.l) { st.l = s.l; segL.set(String(st.l + 1), true); }
        insp.pin(s);   // onPin redraws: the stage lights up, later stages fade
      } else insp.pin(null);
      paintTour();
    }
    function tour(act) {
      const N = TOUR.length;
      if (!f) return;
      if (act === 'play') {
        if (tourT) { stopTour(); return; }
        if (st.rev >= N - 1) st.rev = -1;
        if (PG.reduced()) { st.rev = N - 1; tourShow(); return; }   // reduced motion: straight to the end
        st.rev++; tourShow();
        tourT = setInterval(() => {
          if (!strip.offsetParent || st.mx !== 'tour' || !f) { stopTour(); return; }
          st.rev++; tourShow();
          if (st.rev >= N - 1) stopTour();
        }, 900);
        paintTour(); return;
      }
      stopTour();
      if (act === 'reset') st.rev = -1;
      if (act === 'fwd') st.rev = Math.min(N - 1, st.rev + 1);
      if (act === 'back') st.rev = Math.max(-1, st.rev - 1);
      tourShow();
    }

    /* ---------- the panel of Inside a block, Why this token and Guess first ---------- */
    const hidden = () => st.mx === 'guess' && st.guess == null;
    const memo = { f: null, c: {} };   // numbers of this forward pass, computed once (gpt-algo.js)
    const cached = (key, fn) => { if (memo.f !== f) { memo.f = f; memo.c = {}; } if (!(key in memo.c)) memo.c[key] = fn(); return memo.c[key]; };
    const blockInfo = () => cached(`b${st.l}:${focus}`, () => A.explainBlock(m, f, st.l, focus));
    // Why this token: the top 4 at the selected position, plus the token that really comes next if it is not among them
    const lensTargets = () => cached(`t${focus}`, () => {
      const z = A.logitsAt(f, focus), top = A.topTokens(z, 5), opts = top.slice(0, 4).map(t => t.id), act = focus < f.n - 1 ? f.ids[focus + 1] : -1;
      if (act >= 0 && !opts.includes(act)) opts.push(act);
      return { top, opts, act };
    });
    const lensTarget = () => { const o = lensTargets().opts; return o.includes(st.tgt) ? st.tgt : o[0]; };
    const lensInfo = () => cached(`l${focus}:${lensTarget()}`, () => A.lens(m, f, focus, { target: lensTarget(), top: 5 }));
    const attrInfo = () => cached(`a${focus}:${lensTarget()}`, () => A.attribution(m, f, focus, lensTarget()));
    // Guess first: the five highest logits at the last position, listed alphabetically so the order does not give the answer away
    const guessRound = () => cached('g', () => {
      const i = f.n - 1, top = A.topTokens(A.logitsAt(f, i), 5), key = id => tk.strs[id].trim().toLowerCase();
      const opts = top.slice().sort((a, b) => (key(a.id) < key(b.id) ? -1 : key(a.id) > key(b.id) ? 1 : a.id - b.id));
      return { i, top, opts, ans: top[0].id };
    });
    const tokName = (id, n) => esc(cut(show(tk.strs[id]), n || 10));
    const sgn = (v, d) => (v >= 0 ? '+' : '−') + Math.abs(v).toFixed(d == null ? 3 : d);
    // a panel id → the Inspector selection it opens (no side effects: hover uses it too)
    function selOf(id) {
      if (!f || !id) return null;
      const l = st.l, i = focus;
      if (id.startsWith('lr:')) return { kind: 'lens', id, k: +id.slice(3) };
      if (id.startsWith('at:')) return { kind: 'attr', id, k: id.slice(3) };
      if (id.startsWith('g:')) return hidden() ? null : { kind: 'logit', id: 'logit:' + id.slice(2), tok: +id.slice(2) };
      if (id.startsWith('b:h')) { const h = +id.slice(3), j = blockInfo().heads[h].top; return { kind: 'cell', id: `cell:${l}:${h}:${i}:${j}`, l, h, i, j }; }
      const res = (ll, part) => ({ kind: 'res', id: `res:${ll}:${part}`, l: ll, part });
      switch (id) {
        case 'b:xin': case 'sr:0': return l ? res(l - 1, 'mlp') : { kind: 'emb', id: 'emb:sum', part: 'sum' };
        case 'b:ln1': return { kind: 'ln', id: `ln:ln1:${l}`, site: 'ln1', l };
        case 'b:ln2': return { kind: 'ln', id: `ln:ln2:${l}`, site: 'ln2', l };
        case 'b:q': case 'b:k': case 'b:v': return { kind: 'qkv', id: 'qkv:' + id[2], which: id[2] };
        case 'b:cat': return { kind: 'cat', id: 'cat:' + l, l };
        case 'b:wo': return { kind: 'attn', id: 'attn:' + l, l };
        case 'b:add1': case 'sr:1': return res(l, 'att');
        case 'b:w1': case 'b:gelu': case 'b:w2': return { kind: 'mlp', id: 'mlp:' + l, l };
        case 'b:add2': case 'sr:2': return res(l, 'mlp');
        case 'sr:3': return { kind: 'block', id: 'block' + l, l };
      }
      return null;
    }
    function boxClick(id) {
      const s = selOf(id); if (!s) return;
      if (s.kind === 'cell') { st.h = s.h; segH.set(String(st.h + 1), true); save(); }   // the Q, K, V cards follow the head
      st.box = id;
      insp.toggle(s);   // onPin redraws the panel
    }
    // the panel id shown as selected: the box last clicked, while its card is pinned
    function boxOn() { const p = insp.pinned, s = st.box && selOf(st.box); return p && s && p.kind === s.kind && p.id === s.id ? st.box : null; }
    function renderPanel() {
      if (!PANEL.has(st.mx)) return;
      let h = `<p class="gp-hint">${MODES.find(x => x[0] === st.mx)[2]}</p>`;
      if (!f) h += '<p class="gp-empty">Type a prompt: the model needs at least one token.</p>';
      else h += st.mx === 'block' ? blockPanel() : st.mx === 'lens' ? lensPanel() : guessPanel();
      panel.innerHTML = h;
    }
    const arrowL = (x, y) => `<path class="gp-ah" d="M${x} ${y}l8 -4.5v9z"/>`;
    // Inside a block: one transformer block for the selected token, every box with its number from this pass
    function blockPanel() {
      const l = st.l, i = focus, e = blockInfo(), on = boxOn(), D = PG.dg({ sel: on }), d = f.d, Lr = f.layers[l], HC = ['blue', 'orange', 'teal', 'purple'];
      const Y0 = 22, Y1 = Y0 + 196, YS = Y1 + 132;
      let s = D.lab(56, Y0 - 9, 'Stream', 'h') + D.lab(128, Y0 - 9, `Attention · ${cfg.H} heads of ${f.dk}`, 'h', 'start') + D.lab(128, Y1 - 10, `MLP · ${d} → ${f.F} → ${d}`, 'h', 'start');
      // lines first, boxes on top
      s += `<path class="pg-e" d="M56 ${Y0 + 36}V${Y0 + 138}M56 ${Y0 + 174}V${Y1 + 52}M56 ${Y1 + 88}V${Y1 + 98}M56 ${Y0 + 62}H128M56 ${Y1 + 18}H128"/>`;
      [Y0 + 19, Y0 + 64, Y0 + 109].forEach(cy => { s += D.edge(214, Y0 + 62, 236, cy); for (let hh = 0; hh < cfg.H; hh++) s += D.edge(320, cy, 344, Y0 + 15 + 34 * hh); });
      for (let hh = 0; hh < cfg.H; hh++) s += D.edge(494, Y0 + 15 + 34 * hh, 514, Y0 + 67);
      s += D.edge(564, Y0 + 67, 578, Y0 + 67) + `<path class="pg-e" d="M606 ${Y0 + 98}V${Y0 + 156}H114M567 ${Y1 + 36}V${Y1 + 70}H114"/>` + arrowL(106, Y0 + 156) + arrowL(106, Y1 + 70);
      s += D.edge(214, Y1 + 18, 236, Y1 + 18) + D.edge(336, Y1 + 18, 358, Y1 + 18) + D.edge(478, Y1 + 18, 500, Y1 + 18);
      s += D.node('b:xin', 6, Y0, 100, 36, 'slate', 'x in', `‖x‖ ${F(e.xin, 2)}`);
      s += D.node('b:ln1', 128, Y0 + 44, 86, 36, 'green', 'LN₁', `σ ${F(e.ln1.sigma, 2)}`);
      s += D.node('b:q', 236, Y0 + 2, 84, 34, 'blue', 'Q', `‖q‖ ${F(e.q, 2)}`) + D.node('b:k', 236, Y0 + 47, 84, 34, 'slate', 'K', `‖k‖ ${F(e.k, 2)}`) + D.node('b:v', 236, Y0 + 92, 84, 34, 'teal', 'V', `‖v‖ ${F(e.v, 2)}`);
      e.heads.forEach((hd, hh) => { s += D.node('b:h' + hh, 344, Y0 + 34 * hh, 150, 30, HC[hh % 4], `Head ${hh + 1} → “${tokName(f.ids[hd.top], 8)}”`, `${pct(hd.w)} · ‖o‖ ${F(hd.out, 2)}`); });
      s += D.node('b:cat', 514, Y0 + 36, 50, 62, 'purple', 'concat', `${cfg.H}×${f.dk}`);
      s += D.node('b:wo', 578, Y0 + 36, 56, 62, 'purple', 'W<tspan dy="3" font-size="9">O</tspan>', `‖·‖ ${F(e.attOut, 1)}`);
      s += D.node('b:add1', 6, Y0 + 138, 100, 36, 'slate', 'x′ = x + Attn', `‖x′‖ ${F(e.xMid, 2)}`);
      s += D.node('b:ln2', 128, Y1, 86, 36, 'green', 'LN₂', `σ ${F(e.ln2.sigma, 2)}`);
      s += D.node('b:w1', 236, Y1, 100, 36, 'teal', `W₁ ${d}→${f.F}`, `‖h‖ ${F(e.pre, 1)}`);
      s += D.node('b:gelu', 358, Y1, 120, 36, 'teal', 'GELU', `${e.active} of ${f.F} > 0`);
      s += D.node('b:w2', 500, Y1, 134, 36, 'teal', `W₂ ${f.F}→${d}`, `‖MLP‖ ${F(e.mlpOut, 2)}`);
      s += D.node('b:add2', 6, Y1 + 52, 100, 36, 'slate', 'x″ = x′ + MLP', `‖x″‖ ${F(e.xout, 2)}`);
      s += D.lab(8, Y1 + 112, l < cfg.L - 1 ? `x out → block ${l + 2}` : 'x out → final layer norm', 's', 'start');
      // the add as vectors: x in + attention + MLP = x out, one cell per dimension on one shared scale
      const vecs = [Lr.xin, Lr.attOut, Lr.mlpOut, Lr.xout].map(M => Array.from(M.subarray(i * d, (i + 1) * d)));
      let mx = 1e-9; vecs.forEach(v => v.forEach(t => { if (Math.abs(t) > mx) mx = Math.abs(t); }));
      const cw = 534 / d;
      s += D.lab(8, YS, 'What the block adds · one cell per dimension, orange +, blue −', 'h', 'start');
      ['x in', '+ attention', '+ MLP', '= x out'].forEach((nm, r) => {
        const y = YS + 10 + r * 20;
        s += `<g class="gp-st${on === 'sr:' + r ? ' on' : ''}" data-id="sr:${r}"><rect class="bg" x="2" y="${y - 3}" width="636" height="20" rx="4"/>${D.lab(8, y + 11, nm, '', 'start')}`;
        vecs[r].forEach((t, k) => { s += `<rect x="${(100 + k * cw).toFixed(1)}" y="${y}" width="${(cw + 0.3).toFixed(2)}" height="14" style="fill:var(--p-${t >= 0 ? 'orange' : 'blue'});fill-opacity:${Math.pow(Math.abs(t) / mx, 0.6).toFixed(2)}"/>`; });
        s += '</g>';
      });
      const head = `<div class="gp-line"><span>Block</span>${Array.from({ length: cfg.L }, (_, k) => `<button type="button" class="btn" data-blk="${k}" aria-pressed="${k === l}">${k + 1}</button>`).join('')}<span>· token ${i} (“<b>${esc(cut(tokStr(i), 16))}</b>”) · click any box</span></div>`;
      return head + D.svg(YS + 10 + 4 * 20 + 2, s, `Transformer block ${l + 1} for token ${i}, as a block diagram`);
    }
    // Why this token: the logit lens (no sum claim) and the frozen-scale shares of the logit gap (they add up)
    function lensPanel() {
      const i = focus, T0 = lensTargets(), t = lensTarget(), lz = lensInfo(), at = attrInfo(), top = T0.top, on = boxOn(), D = PG.dg({});
      let h = `<div class="pg-verdict gp-v" style="--c:var(--p-orange)">After token ${i} (“<b>${esc(cut(tokStr(i), 14))}</b>”) the model's favorite next token is “<b>${tokName(top[0].id)}</b>” (${pct(top[0].p)}), then “${tokName(top[1].id)}” (${pct(top[1].p)}), at temperature 1 with nothing cut.${T0.act >= 0 ? ` The text goes on with “<b>${tokName(T0.act)}</b>”.` : ''}</div>`;
      h += `<div class="gp-line gp-tg"><span>Explain the token</span>${T0.opts.map(id => `<button type="button" class="btn" data-tgt="${id}" aria-pressed="${id === t}" title="${id === T0.act && !top.slice(0, 4).some(u => u.id === id) ? 'the token that actually comes next' : 'rank ' + (top.findIndex(u => u.id === id) + 1) + ' at this position'}">${tokName(id)}</button>`).join('')}</div>`;
      // the logit lens
      const NR = lz.length, rh = 22;
      let s = D.lab(6, 12, 'after', 'h', 'start') + D.lab(126, 12, 'top 3 next tokens if the model stopped here', 'h', 'start') + D.lab(470, 12, 'p(target) · rank', 'h', 'start');
      lz.forEach((r, k) => {
        const y = 18 + k * rh, last = k === NR - 1, nm = k === 0 ? 'embedding' : `+ ${r.part === 'att' ? 'attention' : 'MLP'} ${r.l + 1}${last ? ' = output' : ''}`;
        s += `<g class="gp-row${on === 'lr:' + k ? ' on' : ''}" data-id="lr:${k}"><rect class="bg" x="1" y="${y}" width="638" height="${rh - 2}" rx="4"/>` + D.lab(6, y + 14, last ? `<tspan font-weight="700">${nm}</tspan>` : nm, '', 'start');
        r.top.slice(0, 3).forEach((u, q) => { s += `<text class="pg-lb s" x="${126 + q * 112}" y="${y + 14}"${u.id === t ? ' style="fill:var(--p-orange);font-weight:700"' : ''}>“${tokName(u.id, 7)}” ${pct(u.p)}</text>`; });
        s += `<rect x="470" y="${y + 5}" width="70" height="10" rx="2" style="fill:var(--sunk);stroke:var(--line)"/><rect x="470" y="${y + 5}" width="${Math.max(0.6, 70 * r.target.p).toFixed(1)}" height="10" rx="2" style="fill:var(--p-orange)"/>`;
        s += `<text class="pg-lb s" x="546" y="${y + 14}">${pct(r.target.p)} · #${r.target.rank}</text></g>`;
      });
      h += `<p class="pg-dh">Logit lens · the prediction after each step</p><div class="gp-line"><span>The final layer norm and the output layer applied to the stream at each depth. Target: “<b>${tokName(t)}</b>”.</span></div>` + D.svg(18 + NR * rh + 4, s, 'The logit lens: the most likely next tokens after each sublayer');
      // the shares of the gap z_t − z_r, as a waterfall
      const parts = at.parts.map((p, k) => ({ key: String(k), nm: k === 0 ? 'embedding' : `${p.part === 'att' ? 'attention' : 'MLP'} ${p.l + 1}`, v: p.value })).concat([{ key: 'bias', nm: 'LN bias b', v: at.bias }]);
      let cum = 0;
      const segs = parts.map(p => { const a = cum; cum += p.v; return Object.assign({ a, b: cum }, p); });
      segs.push({ key: 'sum', nm: '= gap', v: at.total, a: 0, b: at.total, sum: true });
      let lo = 0, hi = 0; segs.forEach(q => { lo = Math.min(lo, q.a, q.b); hi = Math.max(hi, q.a, q.b); });
      const X = v => 112 + (v - lo) / (hi - lo || 1) * 440, wh = 20;
      let w = `<path class="pg-e" d="M${X(0).toFixed(1)} 4V${8 + segs.length * wh}"/>`;
      segs.forEach((q, k) => {
        const y = 6 + k * wh, x0 = Math.min(X(q.a), X(q.b)), bw = Math.max(1, Math.abs(X(q.b) - X(q.a))), c = q.sum ? 'purple' : q.v >= 0 ? 'green' : 'rose';
        w += `<g class="gp-row${on === 'at:' + q.key ? ' on' : ''}" data-id="at:${q.key}"><rect class="bg" x="1" y="${y}" width="638" height="${wh - 2}" rx="4"/>` + D.lab(6, y + 13, q.sum ? `<tspan font-weight="700">${q.nm}</tspan>` : q.nm, '', 'start');
        w += `<rect x="${x0.toFixed(1)}" y="${y + 3}" width="${bw.toFixed(1)}" height="12" rx="2" style="fill:var(--p-${c})"/><text class="pg-lb s" x="634" y="${y + 13}" text-anchor="end">${sgn(q.v)}</text></g>`;
      });
      h += `<p class="pg-dh">Why it wins · the shares add up</p><div class="gp-line"><span>z(“<b>${tokName(t)}</b>”) − z(“<b>${tokName(at.r)}</b>”) = <b>${F(at.gap, 3)}</b>: green pushes toward “${tokName(t)}”, rose toward “${tokName(at.r)}”.</span></div>`
        + D.svg(8 + segs.length * wh + 2, w, 'The logit gap split into one share per sublayer')
        + '<p class="gp-hint" style="margin-top:.4em">The shares add up exactly because the final layer norm\'s scale σ is held at its actual value. The lens rows above normalize each stream again, so they do not add up.</p>';
      return h;
    }
    // Guess first: the answer is laid out, invisible, under the guess card, so revealing it does not change the height
    function guessPanel() {
      const g = guessRound(), top = g.top, ans = g.ans, q = esc(cut(tokStr(g.i), 14)), D = PG.dg({});
      const verdict = gid => {
        const ok = gid === ans, gu = top.find(u => u.id === gid) || top[0];
        return `<div class="pg-verdict gp-v" style="--c:var(--p-${ok ? 'green' : 'rose'})"><b>${ok ? 'Right.' : 'Not this time.'}</b> After “${q}” the model ranks “<b>${tokName(ans)}</b>” first (${pct(top[0].p)} at temperature 1). You picked “${tokName(gid)}”${ok ? '' : `, its number ${gu.rank} (${pct(gu.p)})`}.</div>`;
      };
      const bars = pick => {
        let s = '';
        top.forEach((u, r) => {
          const y = 4 + r * 26, bw = 330 * u.p / top[0].p;
          s += `<g class="gp-row" data-id="g:${u.id}"><rect class="bg" x="1" y="${y}" width="638" height="24" rx="4"/><text class="pg-lb s" x="150" y="${y + 16}" text-anchor="end"${u.id === ans ? ' style="font-weight:700"' : ''}>${r + 1}. “${tokName(u.id, 12)}”</text>`
            + `<rect x="160" y="${y + 6}" width="${Math.max(1, bw).toFixed(1)}" height="12" rx="2" style="fill:var(--p-orange)"/><text class="pg-lb s" x="${(166 + bw).toFixed(1)}" y="${y + 16}">${pct(u.p)}</text>`
            + (u.id === pick ? `<text class="pg-lb" x="634" y="${y + 16}" text-anchor="end" style="fill:var(--p-${pick === ans ? 'green' : 'rose'})">◂ your pick</text>` : '') + '</g>';
        });
        return `<p class="pg-dh">The model's five favorites · temperature 1, nothing cut</p>` + D.svg(4 + 5 * 26 + 2, s, 'The five most likely next tokens');
      };
      const next = `<div class="btns" style="margin-top:.5em"><button type="button" class="btn primary" data-next="1"${full() ? ' disabled' : ''}>Next round ›</button><span class="pg-note" style="align-self:center">Score: <b>${st.score[0]}</b> of ${st.score[1]}</span></div><p class="gp-hint" style="margin-top:.3em">Next round adds a token drawn with the temperature, top-k and top-p in the rail (as Sample one does), then asks about the token after it.</p>`;
      if (st.guess == null) {
        return `<div class="pg-gwrap gp-gw"><div class="pg-ghide" aria-hidden="true" inert>${verdict(g.opts[0].id)}${bars(null)}${next}</div>`
          + PG.guessCard({ question: `Which token will the model rank first after “<b>${q}</b>”? Its five favorites, in alphabetical order:`, options: g.opts.map(u => [String(u.id), tokName(u.id, 12), 'blue']), score: st.score }) + '</div>';
      }
      return `<div class="pg-gwrap gp-gw">${verdict(st.guess)}${bars(st.guess)}${next}</div>`;
    }

    /* ---------- modes ---------- */
    function syncRail() {
      const g = st.mx === 'guess';
      runner.el.hidden = bGreedy.el.hidden = genNote.hidden = g; guessNote.hidden = !g;   // these would add the answer as a chip
      gV.hidden = st.mx === 'lens' || g;
      segView.el.hidden = st.mx === 'block';
    }
    function layoutMode() {
      grow.stick(!PANEL.has(st.mx));
      L.stage.classList.toggle('gp-tourm', st.mx === 'tour'); L.stage.classList.toggle('gp-panm', PANEL.has(st.mx));
      syncRail();
    }
    function setMode(v) {
      if (!MODES.some(x => x[0] === v)) return;
      stopTour(); runner.stop(); inRun = false;
      st.mx = v; st.rev = -1; st.guess = null; st.box = null;
      modeBar.set(v); layoutMode();
      if (v === 'guess' && f) { focus = f.n - 1; redist(true); }
      insp.hover(null); insp.pin(null);
      save(); fitStrip(); paintStrip(); metrics(); paintTour(); renderPanel(); draw(); insp.refresh();
    }

    /* ---------- Inspector cards ---------- */
    function barRows(rows) {
      return (ctx, w, h) => {
        const C = PG.col(), lw = 58, rh = h / rows.length, mx = {};
        rows.forEach(r => { const g = r[3] || r[0]; mx[g] = Math.max(mx[g] || 1e-9, ...r[1].map(Math.abs)); });
        rows.forEach(([lab, v, col, g], k) => {
          const mid = k * rh + rh / 2, bw = (w - lw - 6) / v.length, s = (rh / 2 - 2) / mx[g || lab];
          PG.text(ctx, lab, 4, mid, { C, size: 10.5, color: C.ink2 });
          ctx.strokeStyle = C.line; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(lw, mid); ctx.lineTo(w - 4, mid); ctx.stroke();
          ctx.fillStyle = col;
          v.forEach((t, q) => { const hh = t * s; ctx.fillRect(lw + q * bw, hh > 0 ? mid - hh : mid, Math.max(0.8, bw - (bw > 2 ? 0.6 : 0)), Math.abs(hh)); });
        });
      };
    }
    const vecTex = (v, k) => R`\begin{bmatrix}${v.slice(0, k || 4).map(t => n3(t, 2)).join('&')}&\cdots\end{bmatrix}`;
    const noModel = () => ({ title: 'Nothing to show yet', body: '<p>Type a prompt: the model needs at least one token.</p>' });
    const tq = i => `token ${i} (“${esc(tokStr(i))}”)`;

    function tokCard(s) {
      const k = s.k; if (k == null || k >= ids.length) return noModel();
      const C = PG.col(), id = ids[k], ws = winStart(), inWin = k >= ws, str = tk.strs[id];
      const det = tk.encodeDetailed(st.prompt.replace(/[ \t\r\n\f\v]+$/, ''));
      const ch = k < nPrompt && det[k] ? det[k].chunk : null;
      const trace = ch != null ? tk.encodeChunk(ch, true).steps : null;
      const steps = trace ? trace.map((t, r) => `<div class="gp-bs">${t.ids.map(x => `<code${r && t.rank >= 0 && x === 1 + tk.nBase + t.rank ? ' class="nw"' : ''}>${esc(show(tk.strs[x]))}</code>`).join('')}</div>${r ? `<span class="pg-note">merge ${t.rank + 1}: “${esc(show(tk.strs[tk.merges[t.rank][0]]))}” + “${esc(show(tk.strs[tk.merges[t.rank][1]]))}”</span>` : '<span class="pg-note">start: one token per character</span>'}`) : null;
      const rank = tk.rankOf(id);
      const tree = tk.tree(id);
      const depth = n => (n.left ? 1 + Math.max(depth(n.left), depth(n.right)) : 0);
      return {
        kicker: k < nPrompt ? 'Prompt token' : 'Token written by the model', color: id === 0 ? C.rose : C.blue,
        title: id === 0 ? `Unknown character (token 0)` : `Token ${id}: “${esc(show(str))}”`,
        body: (id === 0 ? '<p>This character is outside the tokenizer\'s alphabet (printable ASCII, the American Standard Code for Information Interchange, after typographic quotes and dashes are replaced), so it becomes the unknown token 0. The model saw a few of these in training, mostly Greek letters and symbols.</p>' : '')
          + `<p>${id === 0 ? '' : rank < 0 ? 'A single character of the base alphabet: no merge formed it. ' : `Formed by ${depth(tree)} levels of merges; the last one is merge ${rank + 1} of ${tk.merges.length}: the ${ordinal(rank + 1)} merge learned (at that step, the most frequent pair in the training text). `}A dot · marks a space.</p>`
          + (inWin ? `<p>The model sees it at position ${k - ws} of its ${cfg.T}-token window. Click the model picture to follow its vector.</p>` : `<p class="gp-warn">It lies outside the ${cfg.T}-token window, so the model no longer sees it: the window keeps the last ${cfg.T} tokens.</p>`)
          + (steps ? `<p><b>How BPE split “${esc(show(ch))}”</b> (lowest-rank merge first):</p>${steps.join('')}` : k >= nPrompt ? '<p>The model sampled this token (dashed chip); it was never split from text.</p>' : ''),
        rows: [['token id', id], ['characters', str.length], ['merge rank', rank < 0 ? 'base character' : rank + 1], ['position in the window', inWin ? k - ws : 'outside'], ['vocabulary size', cfg.V]],
        mini: rank < 0 ? null : (ctx, w, h) => {
          const D = depth(tree), lv = h / (D + 1);
          const leaves = []; (function walk(n) { if (n.left) { walk(n.left); walk(n.right); } else leaves.push(n); })(tree);
          const lx = new Map(); leaves.forEach((n, q) => lx.set(n, 8 + (q + 0.5) * (w - 16) / leaves.length));
          const X = n => (n.left ? (X(n.left) + X(n.right)) / 2 : lx.get(n)), Yd = (n, d) => 10 + d * lv;
          (function drawN(n, d) {
            const x = X(n), y = Yd(n, d);
            if (n.left) [n.left, n.right].forEach(c => { ctx.strokeStyle = C.line; ctx.lineWidth = 1.2; ctx.beginPath(); ctx.moveTo(x, y + 6); ctx.lineTo(X(c), Yd(c, d + 1) - 6); ctx.stroke(); drawN(c, d + 1); });
            PG.text(ctx, show(n.str), x, y, { C, mono: true, size: 10.5, align: 'center', bold: !n.left ? false : true, color: n.left ? C.blue : C.ink2, halo: true });
          })(tree, 0);
        },
        foot: 'The tree shows how the token was built from single characters, one learned merge at a time.'
      };
    }

    function embCard(s) {
      if (!f) return noModel();
      const C = PG.col(), i = focus, id = f.ids[i], d = f.d;
      const e = Array.from(f.E.subarray(i * d, (i + 1) * d)), p = Array.from(f.P.subarray(i * d, (i + 1) * d)), x = Array.from(f.x0.subarray(i * d, (i + 1) * d));
      const cos = e.reduce((t, v, k) => t + v * p[k], 0) / (vnorm(e) * vnorm(p) || 1);
      return {
        kicker: 'Embedding · ' + tq(i), color: s.part === 'pos' ? C.gold : C.blue,
        title: `Token ${id} becomes a vector of ${d} numbers, plus where it sits`,
        body: `<p>The token embedding is row ${id} of a learned ${cfg.V} × ${d} table: the same vector wherever this token appears. The position embedding is row ${i} of a learned ${cfg.T} × ${d} table: the same vector for every token at position ${i}. Their sum enters the first block. The output layer reuses the token table (weight tying), so a token's embedding is also how the model recognizes it as an answer.</p>`,
        tex: [R`\mathbf x^{(0)}_{${i}}=\mathbf e_{${id}}+\mathbf p_{${i}}`, R`${vecTex(x)}=${vecTex(e)}+${vecTex(p)}`],
        rows: [['‖e‖ token', F(vnorm(e), 3)], ['‖p‖ position', F(vnorm(p), 3)], ['‖x⁰‖ sum', F(vnorm(x), 3)], ['cosine(e, p)', F(cos, 3)]],
        mini: barRows([['e (token)', e, C.blue, 'x'], ['p (pos.)', p, C.gold, 'x'], ['x⁰ = e + p', x, C.slate, 'x']]),
        foot: `${d} bars per row, one per dimension, on one scale. In the model picture the same vectors are heat tiles: orange positive, blue negative.`
      };
    }

    function lnCard(s) {
      if (!f) return noModel();
      const C = PG.col(), i = focus, e = A.explainLN(f, s.site, s.l, i), d = f.d;
      const g = s.site === 'lnf' ? m.lnfg : m.layers[s.l][s.site === 'ln1' ? 'ln1g' : 'ln2g'], b = s.site === 'lnf' ? m.lnfb : m.layers[s.l][s.site === 'ln1' ? 'ln1b' : 'ln2b'];
      let kmax = 0; e.x.forEach((v, k) => { if (Math.abs(v) > Math.abs(e.x[kmax])) kmax = k; });
      const where = s.site === 'lnf' ? 'after the last block, before the output layer' : s.site === 'ln1' ? `before the attention of block ${s.l + 1}` : `before the MLP of block ${s.l + 1}`;
      return {
        kicker: (s.site === 'lnf' ? 'Final layer norm' : `Layer norm ${s.site === 'ln1' ? '1' : '2'} · block ${s.l + 1}`) + ' · ' + tq(i), color: C.green,
        title: `Rescale the vector to mean 0 and variance 1, then a learned gain and bias`,
        body: `<p>Layer normalization (LN) works on one token's vector at a time, ${where}. It removes the mean and divides by the standard deviation, so the sublayer always reads numbers in the same range however long the residual stream has grown (here ‖x‖ = ${F(vnorm(e.x), 2)}). Then each dimension gets its own learned gain g and bias b.</p>`,
        tex: [R`\mu=\tfrac1{${d}}\textstyle\sum_k x_k=${n3(e.mu)},\qquad \sigma^2=\tfrac1{${d}}\sum_k (x_k-\mu)^2=${n3(e.v)}`,
          R`\hat x_{${kmax}}=\frac{x_{${kmax}}-\mu}{\sqrt{\sigma^2+10^{-5}}}=\frac{${n3(e.x[kmax])}-(${n3(e.mu)})}{${n3(Math.sqrt(e.v + 1e-5))}}=${n3(e.xhat[kmax])}`,
          R`y_{${kmax}}=g_{${kmax}}\hat x_{${kmax}}+b_{${kmax}}=${n3(g[kmax])}\cdot(${n3(e.xhat[kmax])})+(${n3(b[kmax])})=${n3(e.y[kmax])}`],
        rows: [['mean μ', F(e.mu, 4)], ['variance σ²', F(e.v, 4)], ['‖x‖ in', F(vnorm(e.x), 3)], ['‖x̂‖ normalized (≈ √d = ' + F(Math.sqrt(d), 2) + ')', F(vnorm(e.xhat), 3)], ['‖y‖ out', F(vnorm(e.y), 3)], ['largest |x_k| at dimension', kmax]],
        mini: barRows([['x', e.x, C.slate], ['x̂', e.xhat, C.green, 'n'], ['y = LN(x)', e.y, C.blue, 'n']]),
        foot: 'The formula uses the dimension with the largest |x_k|; every dimension is done the same way.'
      };
    }

    function qkvCard(s) {
      if (!f) return noModel();
      const C = PG.col(), i = focus, l = st.l, hh = st.h, dk = f.dk, o = hh * dk, d = f.d, M = f.layers[l][s.which.toUpperCase()];
      const v = Array.from(M.subarray(i * d + o, i * d + o + dk)), col = s.which === 'q' ? headCol(C, hh) : s.which === 'k' ? C.slate : C.teal;
      const role = { q: 'what this token is looking for', k: 'what this token offers to the tokens after it', v: 'what this token hands over when it is attended to' }[s.which];
      const n = f.n, S = f.layers[l].S[hh];
      let extra = [];
      if (s.which === 'q') { const sc = Array.from({ length: i + 1 }, (_, j) => [S[i * n + j], j]).sort((a, b) => b[0] - a[0]).slice(0, 4); extra = sc.map(([t, j]) => [`score with k of ${esc(tokStr(j))} (${j})`, F(t, 3)]); }
      if (s.which === 'k') { const sc = []; for (let q = i; q < n; q++) sc.push([f.layers[l].att[hh][q * n + i], q]); sc.sort((a, b) => b[0] - a[0]); extra = sc.slice(0, 4).map(([t, q]) => [`weight from query ${esc(tokStr(q))} (${q})`, F(t, 3)]); }
      return {
        kicker: `${s.which.toUpperCase()} · block ${l + 1} · head ${hh + 1} · ${tq(i)}`, color: col,
        title: `The ${{ q: 'query', k: 'key', v: 'value' }[s.which]}: ${role}`,
        body: `<p>Each head has its own ${dk}-number slice of three ${d} × ${d} matrices. The ${{ q: 'query', k: 'key', v: 'value' }[s.which]} of token ${i} is that slice applied to its layer-normalized vector, plus a bias.</p>`,
        tex: [R`\mathbf ${s.which}_{${i}}=W_{${s.which.toUpperCase()}}^{(${hh + 1})}\,\mathrm{LN}_1(\mathbf x_{${i}})+\mathbf b_{${s.which.toUpperCase()}}^{(${hh + 1})}\in\mathbb R^{${dk}}`, R`\mathbf ${s.which}_{${i}}=${vecTex(v, 5)},\quad\lVert\mathbf ${s.which}_{${i}}\rVert=${n3(vnorm(v))}`],
        rows: [['length', F(vnorm(v), 3)], ['largest entry', F(Math.max(...v), 3)], ['smallest entry', F(Math.min(...v), 3)]].concat(extra),
        mini: barRows([['q_' + i, Array.from(f.layers[l].Q.subarray(i * d + o, i * d + o + dk)), headCol(C, hh), 'a'], ['k_' + i, Array.from(f.layers[l].K.subarray(i * d + o, i * d + o + dk)), C.slate, 'a'], ['v_' + i, Array.from(f.layers[l].V.subarray(i * d + o, i * d + o + dk)), C.teal, 'b']]),
        foot: 'Bars: the ' + dk + ' numbers of the head (q and k on one scale).'
      };
    }

    function cellCard(s) {
      if (!f || s.i >= f.n || s.j >= f.n || s.l >= cfg.L) return noModel();
      const C = PG.col(), col = headCol(C, s.h), e = A.explainCell(f, s.l, s.h, s.i, s.j), i = s.i, j = s.j;
      const kicker = `Block ${s.l + 1} · head ${s.h + 1} · query ${i}, key ${j}`;
      if (e.masked) return { kicker, color: col, title: `Masked: token ${i} cannot see token ${j}`, body: `<p>The causal mask lets each token attend only to itself and earlier tokens, because a GPT writes left to right and must not peek at the future. Token ${j} comes after token ${i}, so its score is set to \\(-\\infty\\) before the softmax and its weight is exactly 0.</p>`, tex: R`s_{${i},${j}}=-\infty\ \Rightarrow\ \alpha_{${i},${j}}=0` };
      const ranked = e.alphas.slice(0, i + 1).map((a, jj) => [a, jj]).sort((a, b) => b[0] - a[0]);
      const rows = ranked.slice(0, 7).map(([a, jj]) => { const hi = jj === j, t = `${jj} ${esc(tokStr(jj))}`; return [hi ? `<span class="gp-hi" style="--c:${col}">${t}</span>` : t, `${F(e.scores[jj], 2)} → ${F(a, 3)}`]; });
      if (!ranked.slice(0, 7).some(r => r[1] === j)) rows.push([`<span class="gp-hi" style="--c:${col}">${j} ${esc(tokStr(j))}</span>`, `${F(e.scores[j], 2)} → ${F(e.alpha, 4)}`]);
      const rank = 1 + e.alphas.slice(0, i + 1).filter(a => a > e.alpha).length;
      const prod = e.q.map((t, k) => t * e.k[k]);
      return {
        kicker, color: col,
        title: `Token ${i} gives ${pct(e.alpha)} of its attention to token ${j}`,
        body: `<p>Query: ${tq(i)}. Key: ${tq(j)}. The weight compares what token ${i} looks for with what token ${j} offers, against every other token ${i} may see (0 to ${i}).</p>`,
        tex: [R`s_{${i},${j}}=\frac{\mathbf q_{${i}}\cdot\mathbf k_{${j}}}{\sqrt{d_k}}=\frac{${n3(e.dot)}}{\sqrt{${e.dk}}}=${n3(e.scaled)}`,
          R`\alpha_{${i},${j}}=\frac{e^{s_{${i},${j}}-m}}{\sum_{j'\le ${i}}e^{s_{${i},j'}-m}}=\frac{e^{${n3(e.scaled - e.maxShift, 3)}}}{${n3(e.Zshift)}}=${n3(e.alpha)},\quad m=\max_{j'}s_{${i},j'}=${n3(e.maxShift)}`,
          R`\mathbf o_{${i}}=\sum_{j'\le ${i}}\alpha_{${i},j'}\mathbf v_{j'},\quad\lVert\alpha_{${i},${j}}\mathbf v_{${j}}\rVert=${n3(vnorm(e.contrib))},\ \lVert\mathbf o_{${i}}\rVert=${n3(vnorm(e.out))}`],
        steps: [`Dot product: multiply the ${e.dk} numbers of q and k pairwise and add (third row of bars): ${F(e.dot, 3)}. Dividing by √${e.dk} = ${F(Math.sqrt(e.dk), 2)} keeps the scores in a range where the softmax does not saturate.`,
          `Softmax over the row (the table, top weights first): every weight is positive and they add to 1. Key ${j} ranks ${rank} of ${i + 1}. The formula subtracts the largest score (${F(e.maxShift, 2)}) first, which does not change the result.`,
          `The head's output for token ${i} is the weighted average of the value vectors; token ${j} brings \\(\\alpha\\mathbf v_{${j}}\\) (fifth row of bars).`],
        rows: [['key (token) · score s → weight α', '']].concat(rows).concat([['row entropy', `${F(e.entropy, 3)} nats (max ln ${i + 1} = ${F(e.maxEntropy, 3)})`]]),
        mini: barRows([['q_' + i, e.q, col, 'qk'], ['k_' + j, e.k, C.slate, 'qk'], ['q ⊙ k', prod, C.purple], ['v_' + j, e.v, C.teal, 'v'], ['α·v_' + j, e.contrib, col, 'v'], ['o_' + i, e.out, C.green, 'v']]),
        foot: 'Bars: one per dimension of the head. q and k share a scale; v, α·v and o share another.'
      };
    }

    function headCard(s) {
      if (!f || s.l >= cfg.L) return noModel();
      const C = PG.col(), col = headCol(C, s.h), hs = A.headStats(f)[s.l][s.h], n = f.n, a = f.layers[s.l].att[s.h], i = focus, dk = f.dk;
      const o = Array.from(f.layers[s.l].heads.subarray(i * f.d + s.h * dk, i * f.d + (s.h + 1) * dk));
      return {
        kicker: `Block ${s.l + 1} · head ${s.h + 1}`, color: col,
        title: `Where this head looks: ${headLabel(hs)}`,
        body: `<p>On this prompt, averaged over ${n < 2 ? 'the tokens after the first (there are none yet)' : `the tokens 1 to ${n - 1}`}: how much attention a token gives to the token just before it, to itself and to the first token. Heads in the same block run side by side, each on its own ${dk}-number slice; different heads learn different habits. A previous-token head copies information one step forward, which later heads build on.</p>`,
        tex: [n < 2 ? R`\text{one token: it can only attend to itself, }\alpha_{0,0}=1` : R`\bar\alpha_{\text{prev}}=\frac1{${n - 1}}\sum_{i=1}^{${n - 1}}\alpha_{i,i-1}=${n3(hs.prev)}`, R`\mathbf o^{(${s.h + 1})}_{${i}}=\sum_{j\le ${i}}\alpha_{${i},j}\mathbf v_j,\quad\lVert\mathbf o^{(${s.h + 1})}_{${i}}\rVert=${n3(vnorm(o))}`],
        rows: [['previous token', pct(hs.prev)], ['itself', pct(hs.self)], ['first token', pct(hs.first)], ['mean row entropy', F(hs.entropy, 3) + ' nats']].concat(A.headStats(f)[s.l].map((t, h2) => [`head ${h2 + 1}: prev / self / first`, `${pct(t.prev)} / ${pct(t.self)} / ${pct(t.first)}`])),
        mini: (ctx, w, hgt) => {
          const cs = Math.min((hgt - 8) / n, (w - 16) / n), ox = (w - cs * n) / 2, oy = 4;
          for (let q = 0; q < n; q++) for (let j = 0; j < n; j++) { ctx.fillStyle = j > q ? C.sunk : PG.mix(C.surface, col, Math.pow(a[q * n + j], 0.6)); ctx.fillRect(ox + j * cs, oy + q * cs, cs + 0.3, cs + 0.3); }
          ctx.strokeStyle = C.line; ctx.strokeRect(ox, oy, cs * n, cs * n);
        },
        foot: 'Click a head thumbnail in the model picture (or use Block and Head in the rail) to show it large on the right.'
      };
    }

    function attnCard(s) {
      if (!f) return noModel();
      const C = PG.col(), i = focus, e = A.explainHeads(m, f, s.l, i);
      return {
        kicker: `Multi-head attention · block ${s.l + 1} · ${tq(i)}`, color: C.purple,
        title: `${cfg.H} heads, concatenated, then mixed by W_O`,
        body: `<p>Each head returns ${f.dk} numbers for token ${i}. Side by side they make ${f.d} numbers, which the output matrix \\(W_O\\) mixes back into the residual stream. Splitting \\(W_O\\) by columns shows how much each head adds on its own.</p>`,
        tex: [R`\mathrm{Attn}(\mathbf x_{${i}})=W_O\big[\mathbf o^{(1)};\dots;\mathbf o^{(${cfg.H})}\big]+\mathbf b_O=\sum_{h=1}^{${cfg.H}}W_O^{(h)}\mathbf o^{(h)}+\mathbf b_O`, R`\lVert\mathrm{Attn}(\mathbf x_{${i}})\rVert=${n3(vnorm(e.attOut))}`],
        rows: e.heads.map(t => [`head ${t.h + 1}: ‖o‖ → ‖W_O⁽ʰ⁾o‖`, `${F(vnorm(t.head), 3)} → ${F(t.projNorm, 3)}`]).concat([['bias ‖b_O‖', F(vnorm(e.bias), 3)], ['sum: ‖Attn‖ added to the stream', F(vnorm(e.attOut), 3)]]),
        mini: barRows(e.heads.map(t => [`head ${t.h + 1}`, t.proj, headCol(C, t.h), 'p']).concat([['sum', e.attOut, C.purple, 'p']])),
        foot: 'Bars: each head\'s contribution after W_O (' + f.d + ' numbers), and their sum with the bias.'
      };
    }

    function mlpCard(s) {
      if (!f) return noModel();
      const C = PG.col(), i = focus, e = A.explainMLP(m, f, s.l, i, 6), u = e.top[0];
      return {
        kicker: `Multilayer perceptron (MLP) · block ${s.l + 1} · ${tq(i)}`, color: C.teal,
        title: `${cfg.d} → ${cfg.F} → ${cfg.d}: widen, bend with GELU, narrow`,
        body: `<p>The MLP works on each token separately: it widens the layer-normalized vector to ${cfg.F} hidden units, passes each through the Gaussian error linear unit (GELU), and projects back to ${cfg.d}. Here ${e.active} of ${cfg.F} units are positive after GELU. Many people think of the MLP as the model's memory of facts and patterns; attention moves information between tokens, the MLP transforms it in place.</p>`,
        tex: [R`\mathbf h=W_1\,\mathrm{LN}_2(\mathbf x_{${i}})+\mathbf b_1,\quad \mathrm{MLP}=W_2\,\mathrm{GELU}(\mathbf h)+\mathbf b_2`,
          R`\mathrm{GELU}(z)=\tfrac12 z\Big(1+\tanh\big(\sqrt{2/\pi}\,(z+0.044715z^3)\big)\Big)`,
          R`\text{unit }${u.u}:\ \mathrm{GELU}(${n3(u.pre)})=${n3(u.act)},\ \ \lVert ${n3(u.act)}\cdot W_2[:,${u.u}]\rVert=${n3(u.push)}`],
        rows: [['unit · h → GELU(h)', 'push on the stream']].concat(e.top.map(t => [`${t.u}: ${F(t.pre, 2)} → ${F(t.act, 2)}`, F(t.push, 3)])).concat([['units > 0 after GELU', `${e.active} of ${cfg.F}`], ['‖MLP output‖', F(vnorm(e.out), 3)]]),
        mini: (ctx, w, h) => {
          // the GELU curve with all hidden units of this token as dots on it
          const xs = e.pre, lo = Math.min(-4, ...xs), hi = Math.max(3, ...xs), v = PG.view({ x0: lo, x1: hi, y0: -0.4, y1: Math.max(1, hi) }, w, h, { pad: 10 });
          ctx.strokeStyle = C.line; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(v.X(lo), v.Y(0)); ctx.lineTo(v.X(hi), v.Y(0)); ctx.moveTo(v.X(0), v.Y(-0.4)); ctx.lineTo(v.X(0), v.Y(Math.max(1, hi))); ctx.stroke();
          ctx.strokeStyle = C.teal; ctx.lineWidth = 2; ctx.beginPath();
          for (let k = 0; k <= 80; k++) { const z = lo + (hi - lo) * k / 80; k ? ctx.lineTo(v.X(z), v.Y(A.gelu(z))) : ctx.moveTo(v.X(z), v.Y(A.gelu(z))); }
          ctx.stroke();
          ctx.fillStyle = PG.rgba(C.orange, 0.45); xs.forEach(z => { ctx.beginPath(); ctx.arc(v.X(z), v.Y(A.gelu(z)), 2, 0, 2 * Math.PI); ctx.fill(); });
          e.top.forEach(t => { ctx.beginPath(); ctx.arc(v.X(t.pre), v.Y(t.act), 3.6, 0, 2 * Math.PI); ctx.strokeStyle = C.ink; ctx.lineWidth = 1.4; ctx.stroke(); });
          PG.text(ctx, `GELU and the ${cfg.F} hidden units of this token (circled: top ${e.top.length})`, 8, 8, { C, size: 10, color: C.ink2 });
        }
      };
    }

    function resCard(s) {
      if (!f) return noModel();
      const C = PG.col(), i = focus, st2 = A.explainResidual(f, i), k = 1 + 2 * s.l + (s.part === 'mlp' ? 1 : 0), cur = st2[k], prev = st2[k - 1];
      return {
        kicker: `Residual stream · ${tq(i)}`, color: C.slate,
        title: `Add, never overwrite: + ${s.part === 'mlp' ? 'MLP' : 'attention'} of block ${s.l + 1}`,
        body: `<p>Each token carries one vector of ${f.d} numbers from the embedding to the output. Every sublayer reads a layer-normalized copy and <i>adds</i> its result. So the final vector is the embedding plus everything each sublayer added, and the gradient flows straight down the additions during training. In the model picture the grey stream gets wider as the vector grows.</p>`,
        tex: [R`\mathbf x\leftarrow\mathbf x+\mathrm{Attn}\big(\mathrm{LN}_1(\mathbf x)\big),\qquad\mathbf x\leftarrow\mathbf x+\mathrm{MLP}\big(\mathrm{LN}_2(\mathbf x)\big)`,
          R`\underbrace{${n3(cur.norm, 2)}}_{\lVert\mathbf x_{\text{after}}\rVert}\ \text{from}\ \underbrace{${n3(prev.norm, 2)}}_{\lVert\mathbf x_{\text{before}}\rVert}\ \text{plus a vector of length}\ ${n3(cur.addNorm, 2)}`,
          R`\mathbf x^{(${cfg.L})}_{${i}}=\mathbf x^{(0)}_{${i}}+\sum_{\ell=1}^{${cfg.L}}\big(\mathrm{Attn}_\ell+\mathrm{MLP}_\ell\big)`],
        rows: [['step', '‖added‖ → ‖x‖']].concat(st2.map((t, q) => [q === k ? `<b>${t.name}</b>` : t.name, `${F(t.addNorm, 2)} → ${F(t.norm, 2)}`])),
        mini: (ctx, w, h) => {
          const mx = Math.max(...st2.map(t => Math.max(t.norm, t.addNorm))), bw = (w - 20) / st2.length;
          st2.forEach((t, q) => {
            const x = 10 + q * bw, hN = (h - 26) * t.norm / mx, hA = (h - 26) * t.addNorm / mx, col = q === 0 ? C.slate : t.part === 'att' ? C.purple : C.teal;
            ctx.fillStyle = PG.rgba(C.slate, 0.25); ctx.fillRect(x + 2, h - 14 - hN, bw - 4, hN);
            ctx.fillStyle = col; ctx.fillRect(x + bw * 0.3, h - 14 - hA, bw * 0.4, hA);
            if (q === k) { ctx.strokeStyle = C.ink; ctx.lineWidth = 1.5; ctx.strokeRect(x + 1, h - 15 - hN, bw - 2, hN + 2); }
            PG.text(ctx, q === 0 ? 'emb' : (t.part === 'att' ? 'A' : 'M') + (t.l + 1), x + bw / 2, h - 6, { C, size: 9.5, align: 'center', color: C.ink2 });
          });
          PG.text(ctx, 'grey: ‖x‖ after each step · colored: ‖what the step added‖', 8, 8, { C, size: 10, color: C.ink2 });
        }
      };
    }

    function logitCard(s) {
      if (!f || !dist) return noModel();
      const C = PG.col(), i = focus, id = s.top ? dist.order[0] : s.tok, z = A.logitsAt(f, i), T = st.temp;
      const r = dist.order.indexOf(id), d = f.d, x = Array.from(f.lnf.Y.subarray(i * d, (i + 1) * d)), e = Array.from(m.tok.subarray(id * d, (id + 1) * d));
      const cut = dist.greedy ? (r ? 'temperature 0 keeps only the top token' : '') : !dist.keepK[id] ? `top-k = ${st.k} keeps only the ${st.k} highest` : !dist.keepP[id] ? `top-p = ${F(st.p, 2)}: the ${dist.nKept} most likely tokens already reach ${F(st.p, 2)} of the probability` : '';
      const last = i === f.n - 1;
      return {
        kicker: `Next token after ${tq(i)}`, color: C.orange,
        title: `“${esc(show(tk.strs[id]))}”: rank ${r + 1}, ${dist.kept[id] ? pct(dist.final[id]) + ' after sampling settings' : 'cut'}`,
        body: `<p>The logit is the dot product of the final layer-normalized vector with this token's embedding (the output layer shares the token table). Temperature divides every logit before the softmax: T &lt; 1 sharpens the distribution, T &gt; 1 flattens it. Top-k keeps the k most likely tokens; top-p keeps the smallest set of top tokens whose probability reaches p (after top-k). The rest are set to 0 and the kept ones are rescaled to add to 1.${last ? '' : ` <b>This is not the last token,</b> so this shows what the model predicted here; the text actually continues with “${esc(show(tk.strs[f.ids[i + 1]]))}”.`}</p>` + (cut ? `<p class="gp-warn">Cut: ${cut}.</p>` : ''),
        tex: [R`z_{${id}}=\mathrm{LN}_f(\mathbf x_{${i}})\cdot\mathbf e_{${id}}=${n3(z[id])}`,
          dist.greedy ? R`T=0:\ \text{always pick } \arg\max_v z_v` : R`p_T(${id})=\frac{e^{z_{${id}}/T}}{\sum_{v}e^{z_v/T}}=\frac{e^{${n3(z[id], 2)}/${n3(T, 2)}}}{\sum_v e^{z_v/${n3(T, 2)}}}=${n3(dist.probsT[id], 4)}`,
          R`p_{\text{final}}(${id})=\frac{p_T(${id})\,[\text{kept}]}{\sum_{\text{kept}}p_T}=\frac{${n3(dist.kept[id] ? dist.probsT[id] : 0, 4)}}{${n3(dist.massKept, 4)}}=${n3(dist.final[id], 4)}`],
        rows: [['logit z', F(z[id], 3)], ['rank', `${r + 1} of ${cfg.V}`], ['softmax at T = 1', pct(dist.base[id])], [`softmax at T = ${F(T, 2)}`, pct(dist.probsT[id])], ['after top-k / top-p', dist.kept[id] ? pct(dist.final[id]) : 'cut (0)'], ['tokens kept', dist.nKept], ['entropy after cuts', F(A.entropy(dist.final), 3) + ' nats']],
        mini: (ctx, w, h) => {
          const N = 40, bw = (w - 16) / N, mx = Math.max(dist.probsT[dist.order[0]], dist.final[dist.order[0]]);
          dist.order.slice(0, N).forEach((v, q) => {
            const x = 8 + q * bw, hT = (h - 22) * dist.probsT[v] / mx, hF = (h - 22) * dist.final[v] / mx;
            ctx.strokeStyle = PG.rgba(C.ink2, 0.6); ctx.lineWidth = 1; ctx.strokeRect(x + 0.5, h - 12 - hT, Math.max(1, bw - 1.5), hT);
            ctx.fillStyle = v === id ? C.ink : C.orange; ctx.fillRect(x, h - 12 - hF, Math.max(1, bw - 1.5), hF);
          });
          PG.text(ctx, `the top ${N} tokens: outline at T, filled after the cuts (this token in ink)`, 8, 8, { C, size: 10, color: C.ink2 });
        },
        foot: `‖LN_f(x)‖ = ${F(vnorm(x), 2)}, ‖e‖ = ${F(vnorm(e), 2)}, cosine = ${F(z[id] / (vnorm(x) * vnorm(e) || 1), 3)}.`
      };
    }

    function blockCard(s) {
      if (!f) return noModel();
      const C = PG.col(), i = focus, Lr = f.layers[s.l], d = f.d;
      const a = Array.from(Lr.attOut.subarray(i * d, (i + 1) * d)), b = Array.from(Lr.mlpOut.subarray(i * d, (i + 1) * d));
      return {
        kicker: `Transformer block ${s.l + 1}`, color: C.blue, title: 'One block: attention, then the MLP, each added to the stream',
        body: `<p>All ${cfg.L} blocks have the same shape and different weights. Pre-layer-norm (as in GPT-2): each sublayer reads a normalized copy of the stream. Block ${s.l + 1} is now the one shown large on the right.</p>`,
        tex: [R`\mathbf x'=\mathbf x+\mathrm{MultiHead}\big(\mathrm{LN}_1(\mathbf x)\big),\qquad \mathbf x''=\mathbf x'+\mathrm{MLP}\big(\mathrm{LN}_2(\mathbf x')\big)`],
        rows: [['‖x‖ in', F(vnorm(Array.from(Lr.xin.subarray(i * d, (i + 1) * d))), 3)], ['‖attention added‖', F(vnorm(a), 3)], ['‖MLP added‖', F(vnorm(b), 3)], ['‖x‖ out', F(vnorm(Array.from(Lr.xout.subarray(i * d, (i + 1) * d))), 3)], ['weights in this block', (4 * d * d + 4 * d + 2 * d * cfg.F + cfg.F + d + 4 * d).toLocaleString()]],
        mini: barRows([['+ attention', a, C.purple, 'x'], ['+ MLP', b, C.teal, 'x']])
      };
    }

    function conceptCard(id) {
      const C = PG.col();
      const cfgRows = [['vocabulary (BPE tokens)', cfg.V], ['context window', cfg.T + ' tokens'], ['width d', cfg.d], ['blocks × heads', `${cfg.L} × ${cfg.H} (d_head = ${cfg.dk})`], ['MLP hidden units', cfg.F], ['parameters', m.nParams.toLocaleString()], ['held-out loss', info.valLoss != null ? `${F(info.valLoss, 3)} nats per token (perplexity ${F(info.valPerplexity, 1)})` : '–'], ['training text', info.corpusChars ? `${info.corpusChars.toLocaleString()} characters of these notes` : '–']];
      if (id === 'pipeline') return {
        kicker: 'Inside a GPT', color: C.blue, title: 'From your text to the next token, in seven steps',
        body: `<p>A GPT (generative pre-trained transformer) only ever answers one question: given these tokens, how likely is each possible next token? Follow your prompt through this one:</p>`,
        steps: ['<b>Tokens.</b> Byte-pair encoding (BPE) splits the text into pieces from a vocabulary of ' + cfg.V + ' (the chips at the top).',
          '<b>Embeddings.</b> Each token becomes a vector of ' + cfg.d + ' numbers: its token embedding plus a position embedding.',
          `<b>${cfg.L} blocks.</b> In each: layer norm (LN), causal multi-head attention (tokens look back at earlier tokens), add; LN, multilayer perceptron (MLP), add.`,
          '<b>Residual stream.</b> The grey band: every sublayer adds to it, nothing is overwritten.',
          '<b>Final LN and logits.</b> The last vector is compared with every token embedding: ' + cfg.V + ' scores.',
          '<b>Softmax.</b> Scores become probabilities; temperature, top-k and top-p reshape them (the bars).',
          '<b>Sample.</b> One token is drawn, appended, and the whole pass runs again.'],
        rows: cfgRows,
        foot: `<span class="gp-warn">This is a tiny model (${m.nParams.toLocaleString()} parameters; GPT-2 small has about 124 million) trained only on the prose of these course notes for a few minutes on a laptop. It imitates their style and vocabulary; its sentences are often wrong and are never facts.</span> Every number in this lab is computed in your browser from the published weights.`
      };
      if (id === 'bpe') return {
        kicker: 'Byte-pair encoding (BPE)', color: C.teal, title: 'Merge the most frequent pair, again and again',
        body: `<p>The tokenizer starts from ${tk.nBase} single characters (printable ASCII, the American Standard Code for Information Interchange) plus an unknown token. While learning, it counts every adjacent pair of tokens in the training text and adds the most frequent pair as a new token, ${tk.merges.length} times, which gives ${cfg.V} tokens. To encode new text it splits it into chunks (a word with its leading space, a digit, a punctuation mark) and applies the learned merges inside each chunk, lowest rank first. Frequent words become one token; rare words fall apart into pieces.</p>`,
        rows: [['first merges', tk.merges.slice(0, 6).map((mm, k) => `“${esc(show(tk.strs[1 + tk.nBase + k]))}”`).join(' ')], ['last merges', tk.merges.slice(-4).map((mm, k) => `“${esc(show(tk.strs[cfg.V - 4 + k]))}”`).join(' ')], ['characters per token here', ids.length ? F(st.prompt.replace(/[ \t\r\n\f\v]+$/, '').length / Math.max(1, nPrompt), 2) : '–']],
        foot: 'Click a token chip to see the merges that formed it. GPT-2 uses the same idea on bytes, with 50,257 tokens.'
      };
      if (id === 'attention') return {
        kicker: 'Causal self-attention', color: C.purple, title: 'Each token looks back and takes a weighted average',
        body: `<p>Every token makes a query, a key and a value (three learned projections, split into ${cfg.H} heads of ${cfg.dk} numbers). A token's query is compared with the keys of itself and all earlier tokens; a softmax turns the scores into weights that add to 1; the output is the weighted average of their values. The causal mask hides later tokens, so the model can be trained on every position of a text at once without seeing the answer.</p>`,
        tex: [R`\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\!\Big(\frac{QK^{\top}}{\sqrt{d_k}}+M\Big)V,\qquad M_{ij}=\begin{cases}0&j\le i\\-\infty&j>i\end{cases}`],
        foot: 'Click a cell of the heat map, or a q, k or v strip above it.'
      };
      if (id === 'mlp') return {
        kicker: 'Multilayer perceptron (MLP)', color: C.teal, title: 'A two-layer network applied to each token on its own',
        body: `<p>After attention has mixed information across tokens, the MLP of each block transforms each token's vector separately: ${cfg.d} → ${cfg.F} → ${cfg.d} with a GELU (Gaussian error linear unit) in between. About two thirds of the weights of a GPT sit in these MLPs.</p>`,
        tex: [R`\mathrm{MLP}(\mathbf a)=W_2\,\mathrm{GELU}(W_1\mathbf a+\mathbf b_1)+\mathbf b_2`],
        rows: [['weights per MLP', (2 * cfg.d * cfg.F + cfg.F + cfg.d).toLocaleString()], ['weights per attention', (4 * cfg.d * cfg.d + 4 * cfg.d).toLocaleString()]]
      };
      if (id === 'residual') return {
        kicker: 'The residual stream', color: C.slate, title: 'One vector per token, added to by every sublayer',
        body: '<p>The grey band down the left of the model picture is the residual stream. Attention and the MLP read a layer-normalized copy and add their output back; layer norms keep each sublayer\'s input in range while the stream itself grows. Click a ⊕ to see how much each step added for the selected token.</p>',
        tex: [R`\mathbf x^{(\ell)}=\mathbf x^{(\ell-1)}+\mathrm{Attn}_\ell+\mathrm{MLP}_\ell`]
      };
      return {
        kicker: 'Sampling', color: C.orange, title: 'Temperature, top-k and top-p',
        body: `<p>The model gives a probability to every one of the ${cfg.V} tokens. How you pick from them changes the text a lot. Greedy (temperature 0) always takes the top token and tends to repeat itself. Temperature T divides the logits: below 1 the distribution sharpens, above 1 it flattens. Top-k keeps only the k most likely tokens; top-p (nucleus sampling) keeps the smallest set of top tokens whose probabilities add up to at least p. The order here: temperature, then top-k, then top-p, then rescale the kept tokens to add to 1 and draw one with a seeded random number generator.</p>`,
        tex: [R`p_T(v)=\frac{e^{z_v/T}}{\sum_{u}e^{z_u/T}},\qquad p_{\text{final}}(v)=\frac{p_T(v)\,[v\text{ kept}]}{\sum_{u\text{ kept}}p_T(u)}`],
        rows: dist ? [['temperature', st.temp === 0 ? '0 (greedy)' : F(st.temp, 2)], ['top-k', st.k || 'off'], ['top-p', st.p >= 1 ? 'off' : F(st.p, 2)], ['tokens kept now', dist.nKept], ['probability mass kept', pct(dist.massKept)]] : null
      };
    }

    // Inside a block: the heads side by side, before W_O mixes them
    function catCard(s) {
      const C = PG.col(), i = focus, e = A.explainBlock(m, f, s.l, i), o = Array.from(f.layers[s.l].heads.subarray(i * f.d, (i + 1) * f.d));
      return {
        kicker: `Concatenate the heads · block ${s.l + 1} · ${tq(i)}`, color: C.purple, title: `${cfg.H} heads of ${f.dk} numbers, side by side: ${f.d} numbers`,
        body: `<p>Each head returns its own weighted average of value vectors, ${f.dk} numbers long. Writing the ${cfg.H} outputs one after another gives one vector of ${f.d} numbers; nothing is added or mixed yet. The output matrix \\(W_O\\) mixes them next (click the W<sub>O</sub> box).</p>`,
        tex: [R`\mathbf c_{${i}}=\big[\mathbf o^{(1)}_{${i}};\dots;\mathbf o^{(${cfg.H})}_{${i}}\big]\in\mathbb R^{${f.d}},\qquad\lVert\mathbf c_{${i}}\rVert^2=\sum_{h}\lVert\mathbf o^{(h)}_{${i}}\rVert^2`, R`\lVert\mathbf c_{${i}}\rVert=${n3(e.cat)}`],
        rows: e.heads.map(t => [`head ${t.h + 1}: looks most at token ${t.top} (“${esc(tokStr(t.top))}”)`, `${pct(t.w)} · ‖o‖ ${F(t.out, 3)}`]).concat([['‖concatenation‖', F(e.cat, 3)]]),
        mini: barRows([['c = [o¹;…;o⁴]', o, C.purple]]),
        foot: `The bars are the ${f.d} numbers, head 1 first (${f.dk} each).`
      };
    }
    // Why this token: one row of the logit lens
    function lensCard(s) {
      const C = PG.col(), i = focus, lz = lensInfo(), r = lz[s.k], t = lensTarget(), NR = lz.length;
      if (!r) return noModel();
      const nm = id => esc(show(tk.strs[id])), where = s.k === 0 ? 'the embedding' : `${r.part === 'att' ? 'the attention' : 'the MLP'} of block ${r.l + 1}`;
      return {
        kicker: `Logit lens · after ${where} · ${tq(i)}`, color: C.orange,
        title: s.k === NR - 1 ? `The model's real output: “${nm(r.top[0].id)}” first (${pct(r.top[0].p)})` : `If the model stopped here, it would say “${nm(r.top[0].id)}” (${pct(r.top[0].p)})`,
        body: `<p>The logit lens reads the residual stream before the model is finished: apply the final layer norm and the output layer (the token table) to the stream as it is after ${where}, then the softmax at temperature 1. Each reading normalizes the stream with its own mean and scale, so the rows show how the prediction forms with depth; they are not parts that add up. The last row is the model's real output.</p>`
          + (s.k === 0 && r.top[0].id === f.ids[i] ? `<p>Here the reading after the embedding names the token itself. The output layer reuses the token table (weight tying), so a token's own embedding scores highest against itself; the blocks have to move the stream away from “${nm(f.ids[i])}” toward what comes next.</p>` : ''),
        tex: [R`\mathbf z^{(${s.k})}=\mathrm{LN}_f\big(\mathbf x^{(${s.k})}_{${i}}\big)\,E^{\top},\qquad \mu=${n3(r.mu)},\ \ \sigma=${n3(r.sigma)}`,
          R`p^{(${s.k})}_{${t}}=\frac{e^{z^{(${s.k})}_{${t}}}}{\sum_{v}e^{z^{(${s.k})}_{v}}}=${n3(r.target.p, 4)},\qquad\text{rank }${r.target.rank}\text{ of }${cfg.V}`],
        rows: [['rank · token at this depth', 'probability']].concat(r.top.map(u => [`${u.rank}. “${nm(u.id)}”${u.id === t ? ' (target)' : ''}`, pct(u.p)])).concat([[`target “${nm(t)}” (token ${t})`, `${pct(r.target.p)} · rank ${r.target.rank}`], ['entropy', F(r.entropy, 3) + ' nats']]),
        mini: (ctx, w, h) => {
          const ps = lz.map(q => q.target.p), mx = Math.max(...ps, 1e-9), X = q => 16 + q * (w - 32) / (NR - 1), Y = p => h - 18 - (h - 36) * p / mx;
          ctx.strokeStyle = C.line; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(10, Y(0)); ctx.lineTo(w - 10, Y(0)); ctx.stroke();
          ctx.strokeStyle = C.orange; ctx.lineWidth = 2; ctx.beginPath(); ps.forEach((p, q) => (q ? ctx.lineTo(X(q), Y(p)) : ctx.moveTo(X(q), Y(p)))); ctx.stroke();
          ps.forEach((p, q) => { ctx.beginPath(); ctx.arc(X(q), Y(p), q === s.k ? 4.5 : 2.6, 0, 2 * Math.PI); ctx.fillStyle = q === s.k ? C.ink : C.orange; ctx.fill(); });
          lz.forEach((q, k) => PG.text(ctx, k ? (q.part === 'att' ? 'A' : 'M') + (q.l + 1) : 'emb', X(k), h - 7, { C, size: 9.5, align: 'center', color: k === s.k ? C.ink : C.ink2 }));
          PG.text(ctx, `p(“${show(tk.strs[t])}”) after each step (A: attention, M: MLP)`, 8, 8, { C, size: 10, color: C.ink2 });
        },
        foot: 'Click another row of the lens, or a bar of the shares, in the panel.'
      };
    }
    // Why this token: the shares of the logit gap with the final layer norm's scale frozen (they add up exactly)
    function attrCard(s) {
      const C = PG.col(), i = focus, at = attrInfo(), t = at.t, r = at.r, nm = id => esc(show(tk.strs[id]));
      const pname = (p, k) => (k ? `${p.part === 'att' ? 'attention' : 'MLP'} ${p.l + 1}` : 'embedding');
      const rows = [['share of', 'z(t) − z(r)']].concat(at.parts.map((p, k) => [String(s.k) === String(k) ? `<b>${pname(p, k)}</b>` : pname(p, k), sgn(p.value)]))
        .concat([[s.k === 'bias' ? '<b>bias b of the final LN</b>' : 'bias b of the final LN', sgn(at.bias)], ['sum of the shares', sgn(at.total)], ['z(t) − z(r) from the model', sgn(at.gap)]]);
      const dir = R`(\mathbf e_{${t}}-\mathbf e_{${r}})`;
      const rule = R`z_{${t}}-z_{${r}}=\sum_{\mathbf u}\frac{\big(\mathbf g\odot(\mathbf u-\bar u\,\mathbf 1)\big)\cdot${dir}}{\sigma}+\mathbf b\cdot${dir},\qquad\sigma=${n3(at.sigma)}`;
      const body = `<p>Why “${nm(t)}” (token ${t}) and not “${nm(r)}” (token ${r})? The final layer norm divides the whole stream by one number, its scale σ. Hold σ at its actual value and the rest is linear: the stream is the embedding plus everything each attention and MLP sublayer added, so the gap between the two logits splits exactly into one share per part, plus the bias b of the final layer norm. A positive share pushes toward “${nm(t)}”.</p><p>Removing a part would also change σ, so a share is what the part contributes at the actual scale, not exactly what removing it would cost.</p>`;
      const base = { kicker: `Why “${nm(t)}” and not “${nm(r)}” · ${tq(i)}`, body, rows };
      if (s.k === 'sum') return Object.assign(base, { color: C.purple, title: `The shares add up to the gap: ${sgn(at.total)}`, tex: [rule, R`\textstyle\sum\text{shares}=${n3(at.total)},\qquad z_{${t}}-z_{${r}}=${n3(at.zt)}-(${n3(at.zr)})=${n3(at.gap)}`] });
      const p = s.k === 'bias' ? null : at.parts[+s.k], v = p ? p.value : at.bias;
      if (!p && s.k !== 'bias') return noModel();
      return Object.assign(base, {
        color: v >= 0 ? C.green : C.rose,
        title: p ? `${pname(p, +s.k)[0].toUpperCase() + pname(p, +s.k).slice(1)} ${v >= 0 ? 'pushes toward' : 'pushes against'} “${nm(t)}”: ${sgn(v)}` : `The final layer norm's bias adds ${sgn(v)}`,
        tex: [rule, p ? R`\text{share}=\frac{\big(\mathbf g\odot(\mathbf u-\bar u\,\mathbf 1)\big)\cdot${dir}}{${n3(at.sigma)}}=${n3(v)}` : R`\mathbf b\cdot${dir}=${n3(v)}`]
      });
    }
    function lensIdle() {
      const C = PG.col(), i = focus, at = attrInfo(), lz = lensInfo(), t = at.t, nm = id => esc(show(tk.strs[id]));
      const first = lz.findIndex(r => r.target.rank === 1);
      return {
        kicker: `Why this token · ${tq(i)}`, color: C.orange, title: `How “${nm(t)}” forms, and what pushes it ahead`,
        body: `<p>Two views of the same forward pass. <b>The logit lens</b> (top) applies the final layer norm and the output layer to the residual stream after every sublayer, so you see what the model would predict if it stopped there. <b>The shares</b> (bottom) split the lead of “${nm(t)}” over its best rival “${nm(at.r)}” into one share per sublayer; they add up exactly because the final layer norm's scale is held at its actual value.</p>`,
        rows: [['target', `“${nm(t)}” (token ${t})`], ['rival (best other token)', `“${nm(at.r)}” (token ${at.r})`], ['first ranked 1 after', first < 0 ? 'never' : first === 0 ? 'the embedding' : `${lz[first].part === 'att' ? 'attention' : 'MLP'} ${lz[first].l + 1}`], ['p(target) at the output', pct(lz[lz.length - 1].target.p)], ['logit gap z(t) − z(r)', F(at.gap, 3)], ['frozen scale σ', F(at.sigma, 3)]],
        foot: 'Click a row of the lens or a bar of the shares for its math. Choose another token under “Explain the token”.'
      };
    }
    const guessIdle = () => ({ kicker: 'Guess first', title: 'Make your guess', body: '<p>Which token will the model rank first after the last token? Choose one of the five in the panel. The Inspector explains the answer once you have guessed.</p><p>Hint: the model learned from these course notes only, so it favors their words and phrases.</p>' });

    function explainSel(s) {
      if (s.kind === 'concept') return conceptCard(s.id);
      if (s.kind === 'tok') return s.cur && !f ? noModel() : tokCard(s.cur ? { kind: 'tok', k: winStart() + focus } : s);
      if (!f) return noModel();
      if (hidden()) return guessIdle();   // nothing that could show the answer before the guess
      if (s.kind === 'cat') return catCard(s);
      if (s.kind === 'lens') return lensCard(s);
      if (s.kind === 'attr') return attrCard(s);
      return null;
    }
    const insp = PG.inspector(L.insp, {
      same: (a, b) => a && b && a.kind === b.kind && a.id === b.id,
      idle: () => {
        if (f && st.mx === 'guess') return hidden() ? guessIdle() : logitCard({ top: true });
        if (f && st.mx === 'block') { const c = blockCard({ l: st.l }); c.foot = 'Click any box of the diagram for its math.'; return c; }
        if (f && st.mx === 'lens') return lensIdle();
        return conceptCard('pipeline');
      },
      explain: s => {
        const c = explainSel(s) || explainOld(s);
        if (c && st.mx === 'tour' && st.rev >= 0 && TOUR[st.rev] === s) c.kicker = `Stage ${st.rev + 1} of ${TOUR.length} · ` + (c.kicker || '');
        return c;
      },
      onPin: () => { draw(); renderPanel(); }
    });
    function explainOld(s) {
      if (!f) return noModel();
      if (s.kind === 'emb') return embCard(s);
      if (s.kind === 'ln') return lnCard(s);
      if (s.kind === 'qkv') return qkvCard(s);
      if (s.kind === 'cell') return cellCard(s);
      if (s.kind === 'head') return headCard(s);
      if (s.kind === 'attn') return attnCard(s);
      if (s.kind === 'mlp') return mlpCard(s);
      if (s.kind === 'res') return resCard(s);
      if (s.kind === 'logit') return logitCard(s);
      if (s.kind === 'block') return blockCard(s);
      return noModel();
    }

    /* ---------- start ---------- */
    layoutMode();
    setPrompt();
    const offR = PG.onResize(L.stage, () => { fitStrip(); draw(); }), offT = PG.onTheme(() => { draw(); renderPanel(); insp.refresh(); });
    api.about(`<h2>How to use this lab</h2>
<ul><li><b>Type a prompt</b> or pick one. The text is split into byte-pair encoding (BPE) tokens, the chips at the top, and a small GPT (generative pre-trained transformer) runs on them in your browser: ${cfg.L} transformer blocks, ${cfg.H} attention heads each, ${m.nParams.toLocaleString()} parameters.</li>
<li><b>Follow one token.</b> Click a chip. The model picture on the left shows that token's vector at every step, as heat tiles (orange positive, blue negative): the token and position embeddings, then in each block a layer norm (LN), the attention with a thumbnail of every head, the add to the residual stream (⊕), a second LN, the multilayer perceptron (MLP), another add, and at the bottom the final LN and the logits. The grey band is the residual stream; its width is the length of the vector.</li>
<li><b>Look at attention.</b> Click a head thumbnail (or use Block and Head) to show it on the right: each row of the heat map is one token's attention over the tokens before it. "Text and arcs" tints the prompt by how much the selected token looks at each earlier token.</li>
<li><b>Generate.</b> The bars are the next-token probabilities. Move temperature, top-k and top-p and watch tokens get cut and the rest rescaled. Sample one adds one token drawn from the bars, Greedy adds the most likely one, Generate writes ${GEN_N} tokens in a row, Reset goes back to your prompt.</li>
<li><b>Inspect.</b> Hover anything to preview it in the Inspector; click to pin it. Every card shows the formula with this forward pass's numbers: a token's merges, an embedding, a layer norm's mean and variance, a query, key or value, an attention weight \\(\\alpha_{ij}\\) from \\(\\mathbf q_i\\cdot\\mathbf k_j/\\sqrt{d_k}\\), a head, the MLP's GELU units, the residual stream, a logit and its probability.</li></ul>
<h2>Things to try</h2>
<ul><li><b>Temperature 0 against 1.5.</b> Press Greedy a dozen times, then Reset, set the temperature to 1.5 and press Generate. Greedy text tends to loop; high temperature drifts into made-up words. Where in between does the text read best?</li>
<li><b>Top-p 0.5.</b> Set top-p to 0.5 and watch the bars: often only two or three tokens survive. Which prompts leave the model sure (one token kept) and which leave it unsure?</li>
<li><b>Find the previous-token head.</b> Look at the head thumbnails of block 1 and click the one with a bright line just below the diagonal. Its card gives the share of attention each token gives to the token before it.</li>
<li><b>A word the notes never use.</b> Type "My grandmother bakes" and click each chip: rare words fall apart into many small tokens. Then generate: the model drifts back to course vocabulary, because that is all it has read.</li>
<li><b>What was predicted where.</b> Click a token in the middle of a preset. The bars switch to what the model predicted at that point, and "actual" marks the token that really comes next. How often is the real token in the top three?</li>
<li><b>Watch the stream grow.</b> Click the ⊕ circles from top to bottom: which sublayers add the most to the stream for the last token?</li>
<li><b>When does the model make up its mind?</b> In <i>Why this token</i>, read the logit lens from top to bottom: after which sublayer does the final answer reach rank 1? Then look at the shares: is it one sublayer that decides, or many small pushes?</li>
<li><b>Beat the model.</b> Play ten rounds of <i>Guess first</i> on a preset, then ten on a sentence of your own. Which is easier to predict, and why?</li></ul>
<h2>Modes</h2>
<ul><li><b>The tabs above the lab pick a mode.</b> <i>Classic</i> is the lab as described above. <i>Tour</i> walks the selected token through the model, one stage at a time (Replay, ‹ Step, Step ›, Reset): the token, its embeddings, in each block the layer norm, the attention, the add, the second layer norm, the MLP and the add, then the final layer norm, the logits and the sampling. The stage lights up in the picture, the stages still to come are faded, and the Inspector explains each one with this pass's numbers. Click any part of the picture to jump to its stage.</li>
<li><i>Inside a block</i> draws one transformer block for the selected token as a block diagram with its real numbers: the layer norm's scale σ, the lengths of the queries, keys and values, the token each head looks at most and how much, the concatenation of the heads, the output matrix \\(W_O\\), the add to the stream, the second layer norm and the MLP with how many of its ${cfg.F} hidden units are positive. The strips at the bottom show the add itself: x in, plus what attention adds, plus what the MLP adds, equals x out. Click any box for its math.</li>
<li><i>Why this token</i> shows two views of the prediction at the selected token. The <b>logit lens</b> applies the final layer norm and the output layer to the stream after every sublayer, so you can see the prediction form with depth; each row normalizes the stream again, so the rows do not add up. The <b>shares</b> split the lead of the chosen token over its best rival (the gap between their logits) into one share per sublayer, plus the final layer norm's bias. They add up exactly, because the final layer norm's scale σ is held at its actual value. Choose the token to explain under “Explain the token”, including the token that really comes next.</li>
<li><i>Guess first</i> hides the probabilities: pick the token the model ranks first among its five favorites (listed alphabetically), then see the answer and your score. Next round adds a token drawn with the sampling settings and asks again. Your data in this lab is your own prompt: type any text.</li></ul>
<p>Every number in the Inspector is read from the same forward pass that draws the picture. The JavaScript forward pass, tokenizer and sampler, the numbers of the block diagram, the logit lens and the shares (including that they add up to the logit gap) are checked against an independent NumPy implementation that reads the same weights file.</p>`);

    return { setMode, destroy() { runner.destroy(); stopTour(); offR(); offT(); offFlow(); offAtt(); offBars(); insp.destroy(); cancelAnimationFrame(dsoon); clearTimeout(refT); clearTimeout(prT); } };
  }
})();
