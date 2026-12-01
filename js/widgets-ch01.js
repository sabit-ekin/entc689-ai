/* Chapter 1 simulations: Foundations of AI, ML, generative AI and tools.
   c1nest       nested picture AI > ML > DL > GenAI, with a "sort it" game (data-mode="sort" starts in it)
   c1timeline   clickable history timeline 1950-today with the two AI winters
   c1nexttoken  bigram next-word model with smoothing and temperature
   c1fair       one decision threshold, two groups: error rates per group
   c1prompt     prompt builder with an ingredient checklist (no model, no network)
   c1order      put the <li> items in the right order (generic)
   c1match      match each <li data-cat> item to its category (generic)
   Contract: Widgets.NAME(el, ctx) -> { redraw(), onSlide?(), destroy?() }
   Pure logic lives in W.c1lib so it can be tested with node (no DOM needed). */
(function () {
  'use strict';
  const root = typeof window !== 'undefined' ? window : globalThis;
  const W = (root.Widgets = root.Widgets || {});
  let uid = 0;
  const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const inkOn = () => !!(root.Ink && root.Ink.tool);
  const pct = (v, d) => (100 * v).toFixed(d == null ? 1 : d) + '%';

  /* ====================================================================
     Pure logic
     ==================================================================== */
  function mulberry(a) { return function () { a |= 0; a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }

  /* ---------- bigram language model (same corpus as the Python cell in Section 1.3) ---------- */
  const CORPUS = [
    'the student asks a question .', 'the student asks a good question .', 'the student asks the teacher .',
    'the student reads the text .', 'the student writes the code .', 'the student checks the answer .',
    'the student trains a model .', 'a student asks a short question .', 'a good student checks the code .',
    'the student learns from the text .',
    'the teacher asks a question .', 'the teacher reads the answer .', 'the teacher checks the code .',
    'the teacher helps the student .', 'the teacher trains a model .', 'the teacher reads the next question .',
    'the model reads the text .', 'the model predicts the next word .', 'the model predicts a word .',
    'the model learns from data .', 'the model writes a short answer .', 'the model writes the code .',
    'a model learns from text .', 'a good model predicts the next word .', 'a model predicts the answer .',
    'the next word is a guess .', 'the answer is a guess .', 'the answer is short .', 'the code is short .',
    'the text is data .', 'the question is good .',
    'data helps the model .', 'a good question helps the student .', 'a short answer helps the teacher .'
  ];
  const ALPHA = 0.01;   // add-alpha smoothing constant
  function bigram(corpus) {
    const sents = corpus.map(s => s.trim().split(/\s+/));
    const vocab = [...new Set(sents.flat())].sort();
    const index = Object.create(null); vocab.forEach((w, i) => (index[w] = i));   // no inherited keys such as 'constructor'
    const V = vocab.length, counts = vocab.map(() => new Array(V).fill(0));
    sents.forEach(ws => { let prev = '.'; ws.forEach(w => { counts[index[prev]][index[w]]++; prev = w; }); });
    return { vocab, index, counts, V };
  }
  // P(next | word) with add-alpha smoothing. An unknown word has an all-zero row, so it comes out uniform.
  function nextProbs(m, word, alpha) {
    const a = alpha == null ? ALPHA : alpha, row = m.index[word] != null ? m.counts[m.index[word]] : new Array(m.V).fill(0);
    const tot = row.reduce((s, v) => s + v, 0) + a * m.V;
    return row.map(c => (c + a) / tot);
  }
  // Temperature: p_T(w) is proportional to p(w)^(1/T), i.e. softmax(log p / T).
  function temper(p, T) {
    const z = p.map(v => Math.log(v) / T), mx = Math.max(...z), e = z.map(v => Math.exp(v - mx)), s = e.reduce((a, b) => a + b, 0);
    return e.map(v => v / s);
  }
  function sampleIndex(p, u) { let c = 0; for (let i = 0; i < p.length; i++) { c += p[i]; if (u < c) return i; } return p.length - 1; }
  const argmax = p => p.reduce((b, v, i) => (v > p[b] ? i : b), 0);
  function nextWord(m, word, o) {
    const p = temper(nextProbs(m, word, o.alpha), o.T), i = o.greedy ? argmax(p) : sampleIndex(p, o.rnd());
    return { word: m.vocab[i], p: p[i] };
  }
  function generate(m, start, o) {
    const out = []; let w = start;
    for (let k = 0; k < (o.max || 12); k++) { const n = nextWord(m, w, o); out.push(n); w = n.word; if (w === '.') break; }
    return out;
  }

  /* ---------- fairness: two groups, Gaussian score distributions ---------- */
  function erf(x) {   // Abramowitz and Stegun 7.1.26, absolute error below 1.5e-7
    const s = x < 0 ? -1 : 1; x = Math.abs(x);
    const t = 1 / (1 + 0.3275911 * x);
    return s * (1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x));
  }
  const Phi = z => 0.5 * (1 + erf(z / Math.SQRT2));
  const pdf = (x, mu, sd) => Math.exp(-0.5 * ((x - mu) / sd) ** 2) / (sd * Math.sqrt(2 * Math.PI));
  // score = the model's estimate that an applicant will repay; approve when score >= threshold.
  // neg = would not repay, pos = would repay: [mean, std]. base = share of the group that would repay.
  const GROUPS = {
    A: { name: 'Group A', neg: [0.35, 0.12], pos: [0.65, 0.12], base: 0.5, share: 0.5 },
    B: { name: 'Group B', neg: [0.40, 0.14], pos: [0.58, 0.14], base: 0.3, share: 0.5 }
  };
  function rates(g, t) {
    const fpr = 1 - Phi((t - g.neg[0]) / g.neg[1]);     // would not repay, approved
    const fnr = Phi((t - g.pos[0]) / g.pos[1]);         // would repay, denied
    const acc = g.base * (1 - fnr) + (1 - g.base) * (1 - fpr);
    const sel = g.base * (1 - fnr) + (1 - g.base) * fpr;   // share approved
    return { fpr, fnr, acc, sel };
  }
  const overallAcc = (tA, tB) => GROUPS.A.share * rates(GROUPS.A, tA).acc + GROUPS.B.share * rates(GROUPS.B, tB).acc;
  // threshold for B that gives B the same FNR (kind 'fnr') or FPR (kind 'fpr') as A has at tA
  function matchThreshold(kind, tA) {
    const k = kind === 'fnr' ? 'pos' : 'neg', a = GROUPS.A[k], b = GROUPS.B[k];
    return b[0] + b[1] * (tA - a[0]) / a[1];
  }

  /* ---------- nested picture ---------- */
  const RINGS = [
    { key: 'none', name: 'Not AI', title: 'Ordinary software and automation', def: 'A fixed procedure with no reasoning, search or learning. The line is fuzzy: once a technique becomes routine, people tend to stop calling it AI.', ex: 'A spreadsheet formula, a sorting routine, a basic on/off thermostat.' },
    { key: 'ai', name: 'AI', title: 'Artificial intelligence', def: 'Any technique that lets a machine do tasks we associate with intelligence: perceiving, reasoning, planning, deciding. The behavior may be written entirely by hand.', ex: 'Route planning by search, rule-based expert systems, a chess engine with hand-written evaluation rules.' },
    { key: 'ml', name: 'ML', title: 'Machine learning', def: 'The part of AI where the behavior is learned from data. You choose a model and a goal; an algorithm fits the parameters to examples.', ex: 'A spam filter fitted to labelled email, a house-price regression, customer clustering.' },
    { key: 'dl', name: 'DL', title: 'Deep learning', def: 'Machine learning with neural networks that have many layers. The network learns its own features from raw inputs such as pixels, audio or text.', ex: 'An image classifier, a speech recognizer, a pedestrian detector.' },
    { key: 'gen', name: 'GenAI', title: 'Generative AI', def: 'Deep learning models trained to produce new content (text, images, audio, code) that resembles their training data, instead of only labelling or scoring inputs.', ex: 'A chatbot built on a large language model, a text-to-image model, a code assistant.' }
  ];
  // ring = index into RINGS of the innermost region that fits. ok = other rings accepted as defensible.
  const ITEMS = [
    { t: 'A chess program that searches ahead and scores positions with rules written by its programmers', ring: 1, why: 'It plans and decides, so it is AI. Nothing is learned from data, so it is not machine learning.' },
    { t: 'A spam filter fitted to thousands of emails labelled spam or not spam (logistic regression)', ring: 2, why: 'Its behavior comes from labelled data, so it is machine learning. The model is a single linear layer, not a deep network.' },
    { t: 'A deep convolutional network that labels photos as cat or dog', ring: 3, why: 'A many-layer neural network trained on data is deep learning. It outputs a label, not new content, so it is not generative.' },
    { t: 'A chatbot built on a large language model', ring: 4, why: 'It produces new text one token at a time: generative AI, which sits inside deep learning.' },
    { t: 'A basic thermostat: heat on below 68 °F, off above', ring: 0, ok: [1], why: 'One fixed rule, no reasoning, no learning: automation. Some textbooks call it the simplest possible agent, so AI is defensible.' },
    { t: 'A navigation app that finds the shortest route with a graph-search algorithm', ring: 1, why: 'Search and planning are classic AI. The route is computed, not learned from examples.' },
    { t: 'A model that predicts house prices with linear regression', ring: 2, why: 'The coefficients are fitted to data: machine learning, and not deep.' },
    { t: 'A text-to-image model that draws a picture from a written description', ring: 4, why: 'It creates new images: generative AI.' },
    { t: 'A medical advice program made of 500 if-then rules written with doctors', ring: 1, why: 'An expert system: it reasons with hand-written knowledge. It is AI, but it does not learn.' },
    { t: 'A deep network that turns recorded speech into a transcript', ring: 3, ok: [4], why: 'Deep learning for certain. It transcribes what was said, so it is usually not counted as generative, although modern recognizers do emit text token by token.' },
    { t: 'A spreadsheet formula that totals a column', ring: 0, why: 'A fixed calculation. No reasoning, search or learning is involved.' },
    { t: 'k-means grouping customers by purchase history', ring: 2, why: 'It finds structure in data without labels: machine learning (unsupervised), not deep.' }
  ];
  function gradeSort(item, ring) { return ring === item.ring ? 'right' : (item.ok || []).includes(ring) ? 'ok' : 'wrong'; }

  /* ---------- timeline ---------- */
  const T0 = 1950, TBREAK = 2010, T1 = 2026, X0 = 70, XB = 560, X1 = 970;
  // piecewise-linear time axis: the years after 2010 get more room
  const tx = y => (y <= TBREAK ? X0 + (y - T0) / (TBREAK - T0) * (XB - X0) : XB + (y - TBREAK) / (T1 - TBREAK) * (X1 - XB));
  const EVENTS = [
    { y: 1950, lab: 'Turing test', title: 'Turing asks: can machines think?', what: 'Alan Turing\'s paper "Computing Machinery and Intelligence" proposes the imitation game: can a machine hold a written conversation that a judge cannot tell apart from a person\'s?', why: 'It gave the field a concrete target years before the hardware existed. Conversation as the test of intelligence reads differently in the age of chatbots.' },
    { y: 1956, lab: 'Dartmouth', title: 'The Dartmouth workshop', what: 'A summer workshop at Dartmouth College, proposed by John McCarthy, Marvin Minsky, Nathaniel Rochester and Claude Shannon. The proposal introduced the name "artificial intelligence".', why: 'AI became a field with a name, a community and a bold agenda. Its optimism also set expectations that the next two decades could not meet.' },
    { y: 1958, lab: 'Perceptron', title: 'Rosenblatt\'s perceptron', what: 'Frank Rosenblatt describes the perceptron: one artificial neuron that takes a weighted sum of its inputs, compares it with a threshold, and learns the weights from labelled examples.', why: 'A machine that learns from data instead of following hand-written rules. The units of every modern neural network descend from it.' },
    { y: 1969, lab: 'Perceptrons book', title: 'Minsky and Papert: Perceptrons', what: 'The book "Perceptrons" proves what a single-layer perceptron cannot compute. The famous case is XOR: no single straight line separates its two classes.', why: 'Nobody had a practical way to train networks with hidden layers, so the result looked like a dead end. Interest in neural networks fell for more than a decade.' },
    { band: true, y: 1974, y2: 1980, lab: 'First AI winter', title: 'The first AI winter (roughly 1974 to 1980)', what: 'Early promises such as fluent machine translation had not been met. Programs that worked on toy problems failed on real ones because the number of possibilities exploded, and computers were far too small.', why: 'Critical reviews, among them the 1973 Lighthill report in the UK, led funders in the UK and the US to cut support. The lesson: promises that outrun results cost the whole field.' },
    { y: 1980, lab: 'Expert systems', title: 'Expert systems reach industry', what: 'In the early 1980s companies deploy expert systems: programs that store a specialist\'s knowledge as hundreds or thousands of if-then rules.', why: 'The first commercial success of AI. But every rule had to be written and maintained by hand, and the systems failed as soon as a case fell outside their narrow domain.' },
    { y: 1986, lab: 'Backpropagation', title: 'Backpropagation becomes widely known', what: 'Rumelhart, Hinton and Williams publish "Learning representations by back-propagating errors". Error gradients are passed backward through the layers with the chain rule, so networks with hidden layers can be trained.', why: 'It answered the 1969 objection in practice: multi-layer networks learn XOR and useful internal features. The method had earlier roots; this paper made it widely known.' },
    { band: true, y: 1987, y2: 1993, lab: 'Second AI winter', title: 'The second AI winter (roughly 1987 to 1993)', what: 'Expert systems proved costly to build and maintain and brittle in use. The market for special-purpose AI computers collapsed in 1987 when general-purpose machines caught up.', why: 'Large government programs were scaled back and "AI" became a hard word to raise money with. Work on learning from data continued quietly under other names.' },
    { y: 1989, lab: 'Universal approx.', title: 'Universal approximation theorems', what: 'Cybenko, and independently Hornik, Stinchcombe and White, prove that a network with one hidden layer and enough units can approximate any continuous function on a bounded region as closely as you like.', why: 'There is no limit in principle to what a network can represent. The theorems do not say how many units are needed or whether training will find the weights.' },
    { y: 1997, lab: 'Deep Blue', title: 'Deep Blue defeats Kasparov', what: 'IBM\'s chess computer Deep Blue wins a six-game match against world champion Garry Kasparov.', why: 'A landmark for fast search, a hand-built evaluation function and special hardware, not for learning from data. Not every AI milestone is machine learning.' },
    { y: 2012, lab: 'AlexNet', title: 'AlexNet wins ImageNet', what: 'A deep convolutional network by Krizhevsky, Sutskever and Hinton wins the ImageNet image-recognition challenge with a top-5 error of 15.3%, against 26.2% for the runner-up. It was trained on two graphics cards.', why: 'Three ingredients met: a large labelled dataset, GPU computing and better training methods. Within about two years computer vision had switched to deep learning.' },
    { y: 2014, lab: 'GANs', title: 'Generative adversarial networks', what: 'Goodfellow and colleagues train two networks against each other: a generator that makes images and a discriminator that tries to tell them from real ones.', why: 'Generating realistic images became a deep-learning problem. It is also where today\'s worries about fabricated media begin.' },
    { y: 2016, lab: 'AlphaGo', title: 'AlphaGo defeats Lee Sedol', what: 'DeepMind\'s AlphaGo wins four games of five against one of the world\'s strongest Go players. It combines deep networks, tree search and reinforcement learning.', why: 'Go has far too many positions for the search methods that won at chess. Learned intuition plus search succeeded where hand-written rules had not.' },
    { y: 2017, lab: 'Transformer', title: '"Attention Is All You Need"', what: 'Vaswani and co-authors introduce the transformer, a network for sequences built on attention, with no recurrence.', why: 'A transformer processes all positions of a sequence in parallel, which suits GPUs, so it can be trained on far more text than earlier models. Almost every large language model today is a transformer.' },
    { y: 2018, lab: 'BERT and GPT', title: 'Pretrain, then fine-tune', what: 'Two transformer language models are pretrained on large amounts of unlabelled text and then adapted to specific tasks: GPT, which generates text left to right, and BERT, which reads in both directions.', why: 'One expensive pretraining run could now serve many tasks. This recipe is the root of the term "foundation model".' },
    { y: 2020, lab: 'GPT-3', title: 'GPT-3 and few-shot prompting', what: 'A language model with 175 billion parameters performs many tasks from an instruction and a few examples written in the prompt, with no further training.', why: 'The way to "program" the model became writing a good prompt. That skill is the subject of Section 1.5.' },
    { y: 2022, lab: 'ChatGPT', title: 'ChatGPT and public image generators', what: 'ChatGPT is released in November 2022: a large language model behind a simple chat window that anyone can try. In the same year text-to-image models became publicly available.', why: 'Generative AI moved from research labs to everyday use within weeks, and questions about accuracy, authorship and misuse became everybody\'s questions.' },
    { y: 2023, lab: 'Multimodal, agents', title: 'Multimodal models and agents (2023 onward)', what: 'Leading models accept images and audio as well as text, and are connected to tools such as search, code execution and file access so they can carry out multi-step tasks.', why: 'The system is no longer only a text predictor. Capability goes up, and so do the stakes for security and for checking the results.' }
  ];

  /* ---------- prompt builder ---------- */
  const PROMPT = {
    scenario: 'You have a temperature log from a pump sensor and want an AI assistant to write code that removes noise spikes.',
    vague: 'Fix my sensor data.',
    parts: [
      { key: 'role', name: 'Role', text: 'You are an experienced Python developer who writes clear, commented NumPy code for engineers.', miss: 'wrong level or style' },
      { key: 'context', name: 'Context', text: 'Context: I am an engineering graduate student. I have a temperature log from a pump sensor as a 1-D NumPy array, one reading per second. A few readings are spikes caused by electrical noise. The real temperature never changes by more than 2 °C in one second.', miss: 'the model must guess your data' },
      { key: 'task', name: 'Task', text: 'Task: Write a function clean_spikes(x) that finds each spike and replaces it with the median of its two neighbors.', miss: '"fix" could mean anything' },
      { key: 'constraints', name: 'Constraints', text: 'Constraints: Use only NumPy. Do not change readings that are not spikes. The output must have the same length as the input. If something is unclear, ask me before writing code.', miss: 'extra libraries, silent changes' },
      { key: 'format', name: 'Output format', text: 'Output format: one Python code block, then at most three sentences of explanation, then one test I can run.', miss: 'an essay with the code buried in it' },
      { key: 'examples', name: 'Example', text: 'Example: for the input [20.1, 20.3, 95.0, 20.4] the output is [20.1, 20.3, 20.35, 20.4].', miss: 'edge cases left open' }
    ]
  };
  function buildPrompt(on) {
    const lines = PROMPT.parts.filter(p => on[p.key]).map(p => p.text);
    if (!on.task) lines.push(PROMPT.vague);
    return lines.join('\n\n');
  }
  function scorePrompt(on) {
    const missing = PROMPT.parts.filter(p => !on[p.key]).map(p => p.key);
    return { n: PROMPT.parts.length - missing.length, of: PROMPT.parts.length, missing };
  }

  /* ---------- ordering ---------- */
  // a seeded permutation of 0..n-1 that is never the identity (for n > 1)
  function shuffled(n, seed) {
    const rnd = mulberry(seed || 1), p = [...Array(n).keys()];
    for (let tries = 0; tries < 20; tries++) {
      for (let i = n - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [p[i], p[j]] = [p[j], p[i]]; }
      if (n < 2 || p.some((v, i) => v !== i)) break;
    }
    return p;
  }

  W.c1lib = { mulberry, CORPUS, ALPHA, bigram, nextProbs, temper, sampleIndex, argmax, nextWord, generate, erf, Phi, pdf, GROUPS, rates, overallAcc, matchThreshold, RINGS, ITEMS, gradeSort, EVENTS, tx, PROMPT, buildPrompt, scorePrompt, shuffled };
  if (typeof document === 'undefined') return;   // node: logic only

  /* ====================================================================
     Shared styles (also used by static tables and prompt blocks in the Chapter 1 sections)
     ==================================================================== */
  if (!document.getElementById('c1-style')) {
    const st = document.createElement('style'); st.id = 'c1-style';
    st.textContent = `
.c1-info { font: 400 .86em/1.5 var(--ui); background: var(--sunk); border-radius: 6px; padding: .6em .8em; }
.c1-info h4 { font: 700 1.02em/1.3 var(--ui); margin: 0 0 .3em; color: var(--ink); }
.c1-info p { font: inherit !important; margin: 0 0 .4em; }
.c1-info p:last-child { margin-bottom: 0; }
.c1-info .k { font: 700 .76em var(--ui); letter-spacing: .08em; text-transform: uppercase; color: var(--maroon-ink); margin-right: .4em; }
.c1-seg { display: flex; gap: .3em; flex-wrap: wrap; }
.c1-seg .btn { font-size: .78em; padding: .5em .7em; }
.c1-seg .btn.on { background: var(--maroon); border-color: var(--maroon); color: var(--on-maroon); }
.c1-fb { font: 600 .84em/1.45 var(--ui); min-height: 1.4em; }
.c1-fb.right { color: var(--good); } .c1-fb.wrong { color: var(--warn); }
.c1-nest svg { width: 100%; height: auto; max-height: 19em; display: block; }
.c1-nest svg .rg { cursor: pointer; stroke: var(--rc, var(--ink-2)); stroke-width: 1.6; }
.c1-nest svg .rg.on { stroke-width: 3.4; }
.c1-nest svg .bg { fill: var(--sunk); stroke: var(--line); stroke-dasharray: 5 4; }
.c1-nest svg text { font: 700 13px var(--ui); fill: var(--ink); pointer-events: none; }
.c1-nest svg text.s { font-weight: 600; font-size: 11px; fill: var(--ink-2); }
.c1-card { font: 600 .92em/1.45 var(--ui); border: 1px dashed var(--maroon-ink); border-radius: 6px; padding: .6em .8em; background: var(--surface); }
.c1-tl { overflow-x: auto; }
.c1-tl svg { width: 100%; min-width: 46em; height: auto; display: block; }
.c1-tl .ev { cursor: pointer; }
.c1-tl .ev circle { fill: var(--surface); stroke: var(--p-purple); stroke-width: 2.4; }
.c1-tl .ev.on circle { fill: var(--p-purple); }
.c1-tl .ev text { font: 600 12.5px var(--ui); fill: var(--ink); }
.c1-tl .ev.on text { fill: var(--p-purple); font-weight: 700; }
.c1-tl .ev line { stroke: var(--line); stroke-width: 1.2; }
.c1-tl .ev:focus-visible, .c1-tl .band:focus-visible { outline: 2px solid var(--ink-blue); outline-offset: 2px; }
.c1-tl .band { cursor: pointer; }
.c1-tl .band rect { fill: var(--ink-blue); opacity: .16; }
.c1-tl .band.on rect { opacity: .34; }
.c1-tl .band text { font: 700 11.5px var(--ui); fill: var(--ink-blue); }
.c1-tl .ax { stroke: var(--ink-2); stroke-width: 1.6; }
.c1-tl .tick { font: 600 11px var(--mono); fill: var(--ink-2); }
.c1-tlinfo { display: grid; }
.c1-tlinfo > .c1-tlp { grid-area: 1 / 1; visibility: hidden; }
.c1-tlinfo > .c1-tlp.on { visibility: visible; }
.c1-sent { font: 400 .86em/1.45 var(--mono); background: var(--sunk); border-radius: 6px; padding: .45em .7em; min-height: 3.2em; max-height: 6em; overflow-y: auto; overflow-wrap: anywhere; }
.c1-sent b { color: var(--p-orange); }
.c1-word { font: 600 .9em var(--mono); padding: .45em .6em; border-radius: 6px; border: 1px solid var(--line); background: var(--bg); color: var(--ink); width: 100%; box-sizing: border-box; }
.c1-rates { width: 100%; border-collapse: collapse; font: 600 .8em var(--ui); }
.c1-rates th, .c1-rates td { padding: .32em .4em; border-bottom: 1px solid var(--line); text-align: right; font-variant-numeric: tabular-nums; }
.c1-rates th:first-child, .c1-rates td:first-child { text-align: left; }
.c1-rates th { font-size: .82em; letter-spacing: .05em; text-transform: uppercase; color: var(--ink-2); }
.c1-rates td { font-family: var(--mono); }
.c1-out { font: 400 .8em/1.5 var(--mono); white-space: pre-wrap; overflow-wrap: anywhere; background: var(--sunk); border-radius: 6px; padding: .7em .9em; margin: 0; color: var(--ink); }
html.slides .c1-out { max-height: 17.5em; overflow-y: auto; }
.c1-checks { list-style: none; margin: 0; padding: 0; display: grid; gap: .25em; }
.c1-checks li { font: 600 .8em/1.35 var(--ui) !important; }
.c1-checks label { display: flex; gap: .5em; align-items: flex-start; cursor: pointer; }
.c1-checks small { display: block; font-weight: 400; color: var(--ink-2); }
.c1-checks li.on small { visibility: hidden; }
.c1-meter { display: flex; align-items: center; gap: .7em; font: 700 .86em var(--ui); }
.c1-meter svg { width: 9em; height: 1em; flex: none; }
.c1-rows { display: grid; gap: .3em; }
.c1-row { display: flex; align-items: center; gap: .5em; font: 600 .86em/1.35 var(--ui); background: var(--surface); border: 1px solid var(--line); border-radius: 6px; padding: .35em .55em; }
.c1-row .tx { flex: 1; min-width: 0; }
.c1-row .btn { font-size: .78em; padding: .35em .55em; }
.c1-row select { font: 600 .9em var(--ui); padding: .3em .4em; border-radius: 6px; border: 1px solid var(--line); background: var(--bg); color: var(--ink); max-width: 46%; }
.c1-row.right { border-color: var(--good); background: color-mix(in srgb, var(--good) 12%, var(--surface)); }
.c1-row.wrong { border-color: var(--warn); background: var(--warn-soft); }
.c1-row .pos { font: 600 .85em var(--mono); color: var(--ink-2); width: 1.4em; }
.c1-dots { width: 100%; height: .9em; display: block; }
.c1-pad { padding: .9em; display: grid; gap: .6em; }
html.slides .c1-pad { padding: .6em; gap: .45em; }
html.slides .c1-row { padding: .16em .55em; font-size: .82em; }
table.c1-table { border-collapse: collapse; width: 100%; font: 400 .9em/1.4 var(--ui); margin: .3em 0 1em; }
table.c1-table th, table.c1-table td { border-bottom: 1px solid var(--line); padding: .4em .6em; text-align: left; vertical-align: top; }
table.c1-table th { font: 700 .8em var(--ui); letter-spacing: .06em; text-transform: uppercase; color: var(--ink-2); }
html.slides table.c1-table { font-size: 1.05em; }
.c1-prompt { font: 400 .82em/1.55 var(--mono); white-space: pre-wrap; overflow-wrap: anywhere; background: var(--sunk); border-radius: 6px; padding: .6em .8em; margin: .3em 0 .8em; border-left: 4px solid var(--line); color: var(--ink); }
.c1-prompt.good { border-left-color: var(--good); } .c1-prompt.bad { border-left-color: var(--warn); }
html.slides .c1-prompt { font-size: .95em; }
.c1-two { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: .8em; }
@container (max-width: 680px) { .c1-two { grid-template-columns: minmax(0, 1fr); } }`;
    document.head.appendChild(st);
  }
  const G = () => root.GD;
  const colors = () => { const g = G(); return { ink: g.css('--ink'), ink2: g.css('--ink-2'), line: g.css('--line'), sunk: g.css('--sunk'), surface: g.css('--surface'), maroon: g.css('--maroon-ink'), orange: g.css('--p-orange'), blue: g.css('--ink-blue'), good: g.css('--good'), warn: g.css('--warn'), font: g.css('--ui'), mono: g.css('--mono') }; };
  const markDone = el => { try { if (root.Progress) root.Progress.mark('predict', el.closest('.unit').dataset.id); } catch (e) { /* ignore */ } };

  /* ====================================================================
     c1nest: AI > ML > DL > GenAI
     ==================================================================== */
  W.c1nest = function (el) {
    const seed = 11 + (++uid);
    const mix = (k, c) => `color-mix(in srgb, var(${c}) ${k}%, var(--surface))`;
    el.classList.add('c1-nest');
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'AI, ML, deep learning, generative AI')}</b><span class="stable ok"></span></div>
      <div class="bench-b">
        <div><svg viewBox="0 0 420 300" role="group" aria-label="Nested regions: generative AI inside deep learning inside machine learning inside AI">
          <rect class="rg bg" data-r="0" x="3" y="3" width="414" height="294" rx="8"/>
          <circle class="rg" data-r="1" cx="210" cy="156" r="136" style="fill:${mix(12, '--p-purple')};--rc:var(--p-purple)"/>
          <circle class="rg" data-r="2" cx="210" cy="177" r="106" style="fill:${mix(18, '--p-blue')};--rc:var(--p-blue)"/>
          <circle class="rg" data-r="3" cx="210" cy="198" r="76" style="fill:${mix(24, '--p-teal')};--rc:var(--p-teal)"/>
          <circle class="rg" data-r="4" cx="210" cy="216" r="46" style="fill:${mix(34, '--p-orange')};--rc:var(--p-orange)"/>
          <text class="s" x="12" y="20">Not AI: ordinary software</text>
          <text x="210" y="44" text-anchor="middle">Artificial intelligence</text>
          <text x="210" y="93" text-anchor="middle">Machine learning</text>
          <text x="210" y="143" text-anchor="middle">Deep learning</text>
          <text x="210" y="213" text-anchor="middle">Generative</text><text x="210" y="229" text-anchor="middle">AI</text>
        </svg></div>
        <div class="panel">
          <div class="c1-seg" role="group" aria-label="Mode"><button class="btn on" data-m="explore">Explore</button><button class="btn" data-m="sort">Sort it</button></div>
          <div class="c1-card" hidden></div>
          <div class="c1-seg rings" role="group" aria-label="Regions">${RINGS.map((r, k) => `<button class="btn" data-r="${k}">${r.name}</button>`).join('')}</div>
          <div class="c1-info" aria-live="polite"></div>
          <div class="btns sortb" hidden><button class="btn primary" data-a="next">Next system</button><button class="btn" data-a="again">Start over</button></div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s), $$ = s => [...el.querySelectorAll(s)];
    const S = { mode: 'explore', sel: 4, order: [], k: 0, ok: 0, done: 0, answered: false, round: 0 };
    function showRing(k) {
      const r = RINGS[k];
      $('.c1-info').innerHTML = `<h4>${r.title}</h4><p>${r.def}</p><p><span class="k">Examples</span>${r.ex}</p>`;
    }
    function paint() {
      $$('svg .rg').forEach(c => c.classList.toggle('on', +c.dataset.r === S.sel));
      $$('.rings .btn').forEach(b => b.classList.toggle('on', +b.dataset.r === S.sel));
      $$('[data-m]').forEach(b => b.classList.toggle('on', b.dataset.m === S.mode));
      const sort = S.mode === 'sort';
      $('.c1-card').hidden = !sort; $('.sortb').hidden = !sort;
      $('.stable').textContent = sort ? `${S.ok} of ${S.done} correct · ${Math.max(0, S.order.length - S.done)} left` : 'Click a region';
      if (sort) {
        $('.c1-card').textContent = S.k < S.order.length ? ITEMS[S.order[S.k]].t : 'All systems placed.';
        $('[data-a=next]').disabled = !S.answered || S.k >= S.order.length;
      }
    }
    function startSort() {
      S.order = shuffled(ITEMS.length, seed + S.round++); S.k = 0; S.ok = 0; S.done = 0; S.answered = false; S.sel = -1;
      $('.c1-info').innerHTML = '<p>Where does this system belong? Pick the <b>innermost</b> region that fits, in the picture or with the buttons.</p>';
    }
    function pick(k) {
      if (S.mode === 'explore') { S.sel = k; showRing(k); return paint(); }
      if (S.answered || S.k >= S.order.length) return;
      const it = ITEMS[S.order[S.k]], g = gradeSort(it, k);
      S.sel = it.ring; S.answered = true; S.done++; if (g !== 'wrong') S.ok++;
      const head = g === 'right' ? 'Correct.' : g === 'ok' ? 'Defensible.' : `Not quite: ${RINGS[it.ring].name}.`;
      $('.c1-info').innerHTML = `<p class="c1-fb ${g === 'wrong' ? 'wrong' : 'right'}">${head}</p><p>${it.why}</p>`;
      if (S.done === S.order.length) markDone(el);
      paint();
    }
    $$('svg .rg').forEach(c => c.addEventListener('click', () => { if (!inkOn()) pick(+c.dataset.r); }));
    $$('.rings .btn').forEach(b => (b.onclick = () => pick(+b.dataset.r)));
    $$('[data-m]').forEach(b => (b.onclick = () => {
      S.mode = b.dataset.m;
      if (S.mode === 'sort') startSort(); else { S.sel = 4; showRing(4); }
      paint();
    }));
    $('[data-a=next]').onclick = () => {
      S.k++; S.answered = false; S.sel = -1;
      $('.c1-info').innerHTML = S.k < S.order.length ? '<p>Pick the <b>innermost</b> region that fits.</p>' : `<p class="c1-fb right">Done: ${S.ok} of ${S.order.length}.</p><p>The borders are conventions, not laws. What matters is that you can say where the behavior comes from: hand-written rules, fitted parameters, a deep network, or a model that generates.</p>`;
      paint();
    };
    $('[data-a=again]').onclick = () => { startSort(); paint(); };
    if (el.dataset.mode === 'sort') { S.mode = 'sort'; startSort(); } else showRing(4);
    paint();
    return { redraw() {} };
  };

  /* ====================================================================
     c1timeline
     ==================================================================== */
  W.c1timeline = function (el) {
    const AX = 100, rows = [-34, 36, -62, 64];   // label offsets: up, down, far up, far down
    let n = 0;
    const evs = EVENTS.map((e, i) => Object.assign({ i }, e));
    const marks = evs.map(e => {
      if (e.band) {
        const x = tx(e.y), w = tx(e.y2) - x;
        return `<g class="band" data-i="${e.i}" tabindex="0" role="button" aria-label="${esc(e.title)}"><rect x="${x.toFixed(1)}" y="${AX - 82}" width="${w.toFixed(1)}" height="164" rx="4"/><text x="${(x + w / 2).toFixed(1)}" y="${AX + 94}" text-anchor="middle">${esc(e.lab)}</text></g>`;
      }
      const x = tx(e.y), dy = rows[n++ % 4], ty = AX + dy + (dy < 0 ? -4 : 13);
      return `<g class="ev" data-i="${e.i}" tabindex="0" role="button" aria-label="${e.y}: ${esc(e.title)}"><line x1="${x.toFixed(1)}" y1="${AX}" x2="${x.toFixed(1)}" y2="${AX + dy}"/><circle cx="${x.toFixed(1)}" cy="${AX}" r="6.5"/><text x="${x.toFixed(1)}" y="${ty}" text-anchor="middle">${e.y} ${esc(e.lab)}</text></g>`;
    });
    const ticks = [1950, 1960, 1970, 1980, 1990, 2000, 2010, 2015, 2020, 2025].map(y => `<line class="ax" x1="${tx(y).toFixed(1)}" y1="${AX - 4}" x2="${tx(y).toFixed(1)}" y2="${AX + 4}"/>`).join('');
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'A timeline of AI')}</b><span class="stable ok">Click an event or a shaded band</span></div>
      <div class="c1-pad">
        <div class="c1-tl"><svg viewBox="0 0 1000 198" role="group" aria-label="Timeline of AI from 1950 to today. The scale is wider after 2010.">
          ${marks.filter((m, i) => evs[i].band).join('')}
          <line class="ax" x1="${X0 - 14}" y1="${AX}" x2="${X1 + 14}" y2="${AX}"/>${ticks}
          <text class="tick" x="${X0 - 14}" y="${AX + 94}">1950</text><text class="tick" x="${XB}" y="${AX + 94}" text-anchor="middle">2010 (scale widens)</text><text class="tick" x="${X1 + 14}" y="${AX + 94}" text-anchor="end">today</text>
          ${marks.filter((m, i) => !evs[i].band).join('')}
        </svg></div>
        <div class="c1-info c1-tlinfo">${evs.map(e => `<div class="c1-tlp" aria-hidden="true"><h4>${e.band ? '' : e.y + ' · '}${esc(e.title)}</h4><p><span class="k">What happened</span>${esc(e.what)}</p><p><span class="k">Why it mattered</span>${esc(e.why)}</p></div>`).join('')}</div>
        <div class="btns"><button class="btn" data-a="prev">Earlier</button><button class="btn primary" data-a="next">Later</button><span class="mini pos" style="align-self:center;margin:0 0 0 .4em"></span></div>
      </div>`;
    const $ = s => el.querySelector(s), nodes = [...el.querySelectorAll('[data-i]')], panes = [...el.querySelectorAll('.c1-tlp')];
    let cur = 0;
    function show(i) {
      // every event's text sits in the same grid cell, so the box always has the height of the longest one
      cur = Math.max(0, Math.min(evs.length - 1, i));
      nodes.forEach(nd => nd.classList.toggle('on', +nd.dataset.i === cur));
      panes.forEach((p, k) => { p.classList.toggle('on', k === cur); p.setAttribute('aria-hidden', k === cur ? 'false' : 'true'); });
      $('.pos').textContent = `${cur + 1} of ${evs.length}`;
      $('[data-a=prev]').disabled = cur === 0; $('[data-a=next]').disabled = cur === evs.length - 1;
    }
    nodes.forEach(nd => {
      nd.addEventListener('click', () => { if (!inkOn()) show(+nd.dataset.i); });
      nd.addEventListener('keydown', ev => { if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); ev.stopPropagation(); show(+nd.dataset.i); } });
    });
    $('[data-a=prev]').onclick = () => show(cur - 1);
    $('[data-a=next]').onclick = () => show(cur + 1);
    show(0);
    return { redraw() {} };
  };

  /* ====================================================================
     c1nexttoken: bigram next-word model
     ==================================================================== */
  W.c1nexttoken = function (el) {
    const id = 'c1t' + (++uid), M = bigram(CORPUS), TOP = 8;
    const starts = ['the', 'a', 'model', 'student', 'is'];
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'A tiny next-word model')}</b><span class="stable ok">${CORPUS.length} sentences · ${M.V} tokens · pair counts</span></div>
      <div class="bench-b">
        <div><div class="mini cap"></div><canvas aria-label="Bar chart of next-word probabilities"></canvas></div>
        <div class="panel">
          <div class="ctl"><div class="r"><label for="${id}w">Current word (type or pick)</label></div>
            <input id="${id}w" class="c1-word" list="${id}l" value="the" autocomplete="off" spellcheck="false"><datalist id="${id}l">${M.vocab.map(w => `<option value="${esc(w)}">`).join('')}</datalist></div>
          <div class="c1-seg" role="group" aria-label="Quick picks">${starts.map(w => `<button class="btn" data-w="${w}">${w}</button>`).join('')}</div>
          <div class="ctl"><div class="r"><label for="${id}t">Temperature T</label><output></output></div><input id="${id}t" type="range" min="0.1" max="2.5" step="0.1" value="1"></div>
          <label class="chk"><input type="checkbox" class="greedy"> Always take the most likely word</label>
          <div class="btns"><button class="btn primary" data-a="one">Next word</button><button class="btn" data-a="gen">Whole sentence</button><button class="btn" data-a="reset">Clear</button></div>
          <div class="c1-sent" aria-live="polite"></div>
          <div class="metrics"><div><span>Top word</span><b class="m1">–</b></div><div><span>Its probability</span><b class="m2">–</b></div><div><span>Words ≥ 1%</span><b class="m3">–</b></div></div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s), cv = $('canvas'), inp = $('#' + id + 'w'), tin = $('#' + id + 't');
    const S = { word: 'the', text: ['the'], seed: 5, note: '' };
    let rnd = mulberry(S.seed);
    const opts = () => ({ T: +tin.value, greedy: $('.greedy').checked, rnd });
    function draw() {
      const T = +tin.value, p1 = nextProbs(M, S.word), p = temper(p1, T);
      el.querySelector('.ctl output').textContent = T.toFixed(1);
      const known = M.index[S.word] != null;
      const ord = p.map((v, i) => i).sort((a, b) => p[b] - p[a] || a - b), top = ord.slice(0, TOP);
      $('.cap').textContent = known ? `P(next word | "${S.word}") · bars: at temperature T · blue ticks: T = 1` : `"${S.word}" is not in the vocabulary: smoothing makes every word equally likely`;
      $('.m1').textContent = known ? M.vocab[ord[0]] : '–'; $('.m2').textContent = pct(p[ord[0]]); $('.m3').textContent = p.filter(v => v >= 0.01).length;
      $('.c1-sent').innerHTML = S.text.map((w, k) => (k === S.text.length - 1 && S.text.length > 1 ? `<b>${esc(w)}</b>` : esc(w))).join(' ') + (S.note ? `<br><span style="color:var(--ink-2)">${esc(S.note)}</span>` : '');
      if (!cv.offsetParent) return;
      const { ctx, w, h: H } = G().fit(cv, 1.55), c = colors();
      ctx.clearRect(0, 0, w, H);
      const nrows = TOP + 1, padL = Math.min(96, w * 0.26), padR = 52, rh = (H - 22) / nrows, x0 = padL, x1 = w - padR;
      const rest = 1 - top.reduce((s, i) => s + p[i], 0), rest1 = 1 - top.reduce((s, i) => s + p1[i], 0);
      const items = top.map(i => ({ lab: M.vocab[i] === '.' ? '. (end)' : M.vocab[i], v: p[i], v1: p1[i] })).concat([{ lab: `${M.V - TOP} others`, v: Math.max(0, rest), v1: Math.max(0, rest1), other: true }]);
      const mx = Math.max(0.5, ...items.map(it => Math.max(it.v, it.v1)));
      ctx.font = '600 12px ' + c.font; ctx.textBaseline = 'middle';
      [0, 0.25, 0.5, 0.75, 1].filter(g => g <= mx + 1e-9).forEach(g => { const x = x0 + (x1 - x0) * g / mx; ctx.strokeStyle = c.line; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x, 4); ctx.lineTo(x, H - 18); ctx.stroke(); ctx.fillStyle = c.ink2; ctx.textAlign = 'center'; ctx.fillText(g.toFixed(2), x, H - 8); });
      items.forEach((it, k) => {
        const y = 4 + k * rh, bh = Math.max(6, rh - 6), bw = (x1 - x0) * it.v / mx;
        ctx.fillStyle = it.other ? c.ink2 : c.orange; ctx.globalAlpha = it.other ? 0.45 : 0.9; ctx.fillRect(x0, y + 3, bw, bh); ctx.globalAlpha = 1;
        const xt = x0 + (x1 - x0) * it.v1 / mx; ctx.strokeStyle = c.blue; ctx.lineWidth = 2.4; ctx.beginPath(); ctx.moveTo(xt, y + 1); ctx.lineTo(xt, y + bh + 5); ctx.stroke();
        ctx.fillStyle = c.ink; ctx.textAlign = 'right'; ctx.font = it.other ? '600 12px ' + c.font : '700 13px ' + c.mono; ctx.fillText(it.lab, x0 - 8, y + 3 + bh / 2);
        ctx.textAlign = 'left'; ctx.font = '600 12px ' + c.mono; ctx.fillStyle = c.ink2; ctx.fillText(pct(it.v), Math.max(bw, xt - x0) + x0 + 6, y + 3 + bh / 2);
      });
    }
    function setWord(w) {
      w = String(w || '').trim().toLowerCase().split(/\s+/).pop() || 'the';
      S.word = w; S.text = [w]; S.note = '';
      inp.value = w; draw();
    }
    function step() {
      const n = nextWord(M, S.word, opts());
      S.text.push(n.word); S.note = `picked "${n.word}" with probability ${pct(n.p)}` + (n.word === '.' ? ' · end of sentence' : '');
      S.word = n.word; inp.value = n.word; draw();
    }
    inp.addEventListener('change', () => setWord(inp.value));
    inp.addEventListener('keydown', e => { if (e.key === 'Enter') { e.preventDefault(); setWord(inp.value); } });
    el.querySelectorAll('[data-w]').forEach(b => (b.onclick = () => setWord(b.dataset.w)));
    tin.addEventListener('input', draw);
    $('.greedy').addEventListener('input', draw);
    $('[data-a=one]').onclick = step;
    $('[data-a=gen]').onclick = () => {
      const start = S.word, out = generate(M, start, Object.assign(opts(), { max: 14 }));
      S.text = (start === '.' ? [] : S.text.slice()).concat(out.map(o => o.word));
      const logp = out.reduce((s, o) => s + Math.log(o.p), 0);
      S.note = `${out.length} words picked · typical probability per pick ${pct(Math.exp(logp / out.length))}`;
      S.word = out[out.length - 1].word; inp.value = S.word; draw();
    };
    $('[data-a=reset]').onclick = () => { rnd = mulberry(++S.seed); setWord('the'); };
    draw();
    return { redraw: draw, onSlide: draw };
  };

  /* ====================================================================
     c1fair: one threshold, two groups
     ==================================================================== */
  W.c1fair = function (el) {
    const id = 'c1f' + (++uid);
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'One threshold, two groups')}</b><span class="stable"></span></div>
      <div class="bench-b">
        <div><canvas aria-label="Score distributions for two groups with the decision threshold"></canvas></div>
        <div class="panel">
          <div class="ctl"><div class="r"><label for="${id}a">Threshold, group A</label><output></output></div><input id="${id}a" type="range" min="0.2" max="0.8" step="0.01" value="0.5"></div>
          <div class="ctl"><div class="r"><label for="${id}b">Threshold, group B</label><output></output></div><input id="${id}b" type="range" min="0.2" max="0.8" step="0.01" value="0.5"></div>
          <label class="chk"><input type="checkbox" class="link" checked> Same threshold for both groups</label>
          <div class="btns"><button class="btn" data-a="fnr">Equalize FNR</button><button class="btn" data-a="fpr">Equalize FPR</button><button class="btn" data-a="reset">Reset</button></div>
          <table class="c1-rates"><thead><tr><th>Group</th><th title="False-positive rate: approved, among those who would not repay">FPR</th><th title="False-negative rate: denied, among those who would repay">FNR</th><th>Approved</th><th>Accuracy</th></tr></thead>
            <tbody><tr><td>A</td><td></td><td></td><td></td><td></td></tr><tr><td>B</td><td></td><td></td><td></td><td></td></tr></tbody></table>
          <div class="metrics"><div><span>FPR gap</span><b class="g1">–</b></div><div><span>FNR gap</span><b class="g2">–</b></div><div><span>Overall acc.</span><b class="g3">–</b></div></div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s), cv = $('canvas'), ta = $('#' + id + 'a'), tb = $('#' + id + 'b'), link = $('.link');
    const clamp = v => Math.max(0.2, Math.min(0.8, v));
    const S = { tA: 0.5, tB: 0.5, miss: null };   // miss: the threshold group B would need when it is off the slider   // exact thresholds; the sliders show them to the nearest 0.01
    const show = v => (Math.abs(v * 100 - Math.round(v * 100)) < 1e-6 ? v.toFixed(2) : v.toFixed(3));
    function draw() {
      const tA = S.tA, tB = S.tB, rA = rates(GROUPS.A, tA), rB = rates(GROUPS.B, tB), outs = el.querySelectorAll('.ctl output');
      outs[0].textContent = show(tA); outs[1].textContent = show(tB);
      tb.disabled = link.checked;
      [rA, rB].forEach((r, k) => { const td = el.querySelectorAll('.c1-rates tbody tr')[k].children; td[1].textContent = pct(r.fpr); td[2].textContent = pct(r.fnr); td[3].textContent = pct(r.sel); td[4].textContent = pct(r.acc); });
      const g1 = Math.abs(rA.fpr - rB.fpr), g2 = Math.abs(rA.fnr - rB.fnr);
      $('.g1').textContent = (100 * g1).toFixed(1) + ' pts'; $('.g2').textContent = (100 * g2).toFixed(1) + ' pts'; $('.g3').textContent = pct(overallAcc(tA, tB));
      const st = $('.stable'), tol = 0.0005, eq = g1 < tol && g2 < tol;
      st.className = 'stable ' + (eq ? 'ok' : 'bad');
      st.textContent = eq ? 'Both error rates match' : g1 < tol ? 'FPR matches, FNR does not' : g2 < tol ? 'FNR matches, FPR does not' : 'Error rates differ between groups';
      if (S.miss != null) st.textContent += ` · group B would need t = ${S.miss.toFixed(3)}, outside the 0.20 to 0.80 range`;
      if (!cv.offsetParent) return;
      const { ctx, w, h: H } = G().fit(cv, 1.5), c = colors();
      ctx.clearRect(0, 0, w, H);
      const padL = 10, padR = 10, ph = (H - 26) / 2, X = s => padL + (w - padL - padR) * s, peak = 3.6;
      [['A', tA], ['B', tB]].forEach(([key, t], k) => {
        const g = GROUPS[key], top = k * (ph + 4) + 4, base = top + ph - 16, Y = d => base - (base - top - 14) * d / peak;
        const dn = s => (1 - g.base) * pdf(s, g.neg[0], g.neg[1]), dp = s => g.base * pdf(s, g.pos[0], g.pos[1]);
        const area = (f, a, b, col) => { ctx.beginPath(); ctx.moveTo(X(a), base); for (let s = a; s < b; s += 0.005) ctx.lineTo(X(s), Y(f(s))); ctx.lineTo(X(b), Y(f(b))); ctx.lineTo(X(b), base); ctx.closePath(); ctx.fillStyle = col; ctx.globalAlpha = 0.34; ctx.fill(); ctx.globalAlpha = 1; };
        const curve = (f, col) => { ctx.beginPath(); for (let i = 0; i <= 200; i++) { const s = i / 200, x = X(s), y = Y(f(s)); i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y); } ctx.strokeStyle = col; ctx.lineWidth = 2.2; ctx.stroke(); };
        area(dp, 0, t, c.orange);       // false negatives: would repay, denied
        area(dn, t, 1, c.blue);         // false positives: would not repay, approved
        curve(dn, c.blue); curve(dp, c.orange);
        ctx.strokeStyle = c.line; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(X(0), base); ctx.lineTo(X(1), base); ctx.stroke();
        ctx.strokeStyle = c.ink; ctx.lineWidth = 2; ctx.setLineDash([5, 4]); ctx.beginPath(); ctx.moveTo(X(t), top + 12); ctx.lineTo(X(t), base); ctx.stroke(); ctx.setLineDash([]);
        ctx.font = '700 12px ' + c.font; ctx.fillStyle = c.ink; ctx.textAlign = 'left'; ctx.textBaseline = 'alphabetic';
        ctx.fillText(`${g.name} · ${Math.round(100 * g.base)}% would repay`, padL + 2, top + 10);
        ctx.font = '600 11px ' + c.font; ctx.fillStyle = c.ink2;
        ctx.textAlign = 'right'; ctx.fillText('deny', X(t) - 6, top + 24); ctx.textAlign = 'left'; ctx.fillText('approve', X(t) + 6, top + 24);
        if (k === 1) { ctx.textAlign = 'center'; [0, 0.25, 0.5, 0.75, 1].forEach(s => ctx.fillText(s.toFixed(2), Math.min(w - 14, Math.max(14, X(s))), base + 13)); }
      });
      ctx.font = '600 11px ' + c.font; ctx.textAlign = 'left'; ctx.textBaseline = 'alphabetic';
      const ly = H - 3; let lx = padL + 2;
      [[c.blue, 'would not repay (shaded: approved)'], [c.orange, 'would repay (shaded: denied)']].forEach(([col, txt]) => { ctx.fillStyle = col; ctx.fillRect(lx, ly - 8, 10, 8); ctx.fillStyle = c.ink2; ctx.fillText(txt, lx + 14, ly); lx += 26 + ctx.measureText(txt).width; });
    }
    ta.addEventListener('input', () => { S.miss = null; S.tA = +ta.value; if (link.checked) { S.tB = S.tA; tb.value = ta.value; } draw(); });
    tb.addEventListener('input', () => { S.miss = null; S.tB = +tb.value; draw(); });
    link.addEventListener('input', () => { if (link.checked) { S.tB = S.tA; tb.value = ta.value; } draw(); });
    const match = kind => { link.checked = false; const t = matchThreshold(kind, S.tA); S.tB = clamp(t); S.miss = Math.abs(S.tB - t) > 1e-9 ? t : null; tb.value = S.tB.toFixed(2); draw(); };
    $('[data-a=fnr]').onclick = () => match('fnr');
    $('[data-a=fpr]').onclick = () => match('fpr');
    $('[data-a=reset]').onclick = () => { S.miss = null; link.checked = true; S.tA = S.tB = 0.5; ta.value = 0.5; tb.value = 0.5; draw(); };
    draw();
    return { redraw: draw, onSlide: draw };
  };

  /* ====================================================================
     c1prompt: prompt builder (assembles text only: no model, no network)
     ==================================================================== */
  W.c1prompt = function (el) {
    const id = 'c1p' + (++uid), on = {};
    PROMPT.parts.forEach(p => (on[p.key] = false));
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Prompt builder')}</b><span class="stable"></span></div>
      <div class="bench-b">
        <div><div class="mini">Scenario</div><div class="c1-fb" style="font-weight:400;margin:0 0 .5em">${esc(PROMPT.scenario)}</div>
          <div class="mini">Your prompt · text only: nothing is sent, no model runs</div><pre class="c1-out" aria-live="polite"></pre></div>
        <div class="panel">
          <div class="c1-meter"><svg viewBox="0 0 126 14" role="img" aria-label="Ingredients present">${PROMPT.parts.map((p, k) => `<rect data-k="${k}" x="${k * 21 + 1}" y="1" width="18" height="12" rx="3"/>`).join('')}</svg><span class="sc"></span></div>
          <ul class="c1-checks">${PROMPT.parts.map((p, k) => `<li data-key="${p.key}"><label for="${id}c${k}"><input id="${id}c${k}" type="checkbox" data-key="${p.key}"><span>${p.name}<small>Without it: ${esc(p.miss)}</small></span></label></li>`).join('')}</ul>
          <div class="btns"><button class="btn" data-a="all">All on</button><button class="btn" data-a="none">All off</button><button class="btn" data-a="copy">Copy prompt</button></div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s), boxes = [...el.querySelectorAll('input[type=checkbox]')];
    function draw() {
      const text = buildPrompt(on), sc = scorePrompt(on);
      $('.c1-out').textContent = text;
      el.querySelectorAll('.c1-meter rect').forEach((r, k) => { const is = on[PROMPT.parts[k].key]; r.style.fill = is ? 'var(--good)' : 'var(--sunk)'; r.style.stroke = is ? 'var(--good)' : 'var(--line)'; });
      el.querySelectorAll('.c1-checks li').forEach(li => li.classList.toggle('on', !!on[li.dataset.key]));
      $('.sc').textContent = `${sc.n} of ${sc.of} · ${text.split(/\s+/).filter(Boolean).length} words`;
      const st = $('.stable');
      st.className = 'stable ' + (sc.n === sc.of ? 'ok' : 'bad');
      st.textContent = sc.n === sc.of ? 'Complete: now test it and iterate' : !on.task ? 'No clear task yet' : `${sc.of - sc.n} ingredient${sc.of - sc.n > 1 ? 's' : ''} missing`;
    }
    boxes.forEach(b => b.addEventListener('input', () => { on[b.dataset.key] = b.checked; draw(); }));
    const setAll = v => { boxes.forEach(b => { b.checked = v; on[b.dataset.key] = v; }); draw(); };
    $('[data-a=all]').onclick = () => setAll(true);
    $('[data-a=none]').onclick = () => setAll(false);
    $('[data-a=copy]').onclick = () => {
      const b = $('[data-a=copy]'), done = m => { b.textContent = m; setTimeout(() => (b.textContent = 'Copy prompt'), 1400); };
      try { navigator.clipboard.writeText(buildPrompt(on)).then(() => done('Copied'), () => done('Select the text')); } catch (e) { done('Select the text'); }
    };
    draw();
    return { redraw() {} };
  };

  /* ====================================================================
     c1order: put the items in the right order.
     <div class="bench" data-widget="c1order" data-title="..."><ol><li>first</li><li>second</li>...</ol></div>
     The list is written in the CORRECT order; the widget shuffles it.
     ==================================================================== */
  function dots(n) { return `<svg class="c1-dots" viewBox="0 0 ${n * 16} 12" preserveAspectRatio="xMinYMid meet" role="img" aria-label="Progress">${Array.from({ length: n }, (v, k) => `<circle data-k="${k}" cx="${k * 16 + 6}" cy="6" r="4.5" style="fill:var(--sunk);stroke:var(--line)"/>`).join('')}</svg>`; }
  function paintDots(el, states) { el.querySelectorAll('.c1-dots circle').forEach((c, k) => { const s = states[k], col = s === 'right' ? 'var(--good)' : s === 'wrong' ? 'var(--warn)' : ''; c.style.fill = col || 'var(--sunk)'; c.style.stroke = col || 'var(--line)'; }); }
  W.c1order = function (el) {
    const items = [...el.querySelectorAll('li')].map(li => li.innerHTML.trim()), n = items.length;
    let seed = 3 + n, order = shuffled(n, seed), checked = false, tries = 0;
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Put these in order')}</b><span class="stable"></span></div>
      <div class="c1-pad"><div class="mini">${esc(el.dataset.prompt || 'Earliest at the top. Use the arrows, then check.')}</div>
        <div class="c1-rows"></div>${dots(n)}
        <div class="btns"><button class="btn primary" data-a="check">Check order</button><button class="btn" data-a="show" disabled>Show answer</button><button class="btn" data-a="mix">Shuffle</button></div></div>`;
    const $ = s => el.querySelector(s), rows = $('.c1-rows');
    function draw() {
      const states = order.map((v, k) => (checked ? (v === k ? 'right' : 'wrong') : ''));
      rows.innerHTML = order.map((v, k) => `<div class="c1-row ${states[k]}"><span class="pos">${k + 1}</span><span class="tx">${items[v]}</span><button class="btn" data-up="${k}" aria-label="Move up" ${k === 0 ? 'disabled' : ''}>↑</button><button class="btn" data-dn="${k}" aria-label="Move down" ${k === n - 1 ? 'disabled' : ''}>↓</button></div>`).join('');
      rows.querySelectorAll('[data-up]').forEach(b => (b.onclick = () => move(+b.dataset.up, -1)));
      rows.querySelectorAll('[data-dn]').forEach(b => (b.onclick = () => move(+b.dataset.dn, 1)));
      paintDots(el, states);
      const ok = states.filter(s => s === 'right').length, st = $('.stable');
      st.className = 'stable ' + (checked && ok === n ? 'ok' : 'bad');
      st.textContent = checked ? (ok === n ? 'All in order' : `${ok} of ${n} in the right place`) : '';
      $('[data-a=show]').disabled = tries === 0;
    }
    function move(k, d) {
      const j = k + d; if (j < 0 || j >= n) return;
      [order[k], order[j]] = [order[j], order[k]]; checked = false; draw();
      const b = rows.querySelector(d < 0 ? `[data-up="${j}"]` : `[data-dn="${j}"]`); if (b && !b.disabled) b.focus();
    }
    $('[data-a=check]').onclick = () => { checked = true; tries++; draw(); if (order.every((v, k) => v === k)) markDone(el); };
    $('[data-a=show]').onclick = () => { order = [...Array(n).keys()]; checked = true; draw(); };
    $('[data-a=mix]').onclick = () => { order = shuffled(n, ++seed); checked = false; draw(); };
    draw();
    return { redraw() {} };
  };

  /* ====================================================================
     c1match: match each item to a category.
     <div class="bench" data-widget="c1match" data-cats="A|B|C"><ul><li data-cat="A" data-why="hint">text</li>...</ul></div>
     ==================================================================== */
  W.c1match = function (el) {
    const id = 'c1m' + (++uid);
    const items = [...el.querySelectorAll('li')].map(li => ({ t: li.innerHTML.trim(), cat: li.dataset.cat, why: li.dataset.why || '' })), n = items.length;
    const cats = (el.dataset.cats ? el.dataset.cats.split('|') : [...new Set(items.map(i => i.cat))]).map(s => s.trim());
    const order = shuffled(n, 7 + n);
    let checked = false;
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Match each item')}</b><span class="stable"></span></div>
      <div class="c1-pad"><div class="mini">${esc(el.dataset.prompt || 'Choose the best match for each line, then check.')}</div>
        <div class="c1-rows">${order.map((v, k) => `<div class="c1-row" data-v="${v}"><label class="tx" for="${id}s${k}">${items[v].t}</label><select id="${id}s${k}"><option value="">choose…</option>${cats.map(c => `<option>${esc(c)}</option>`).join('')}</select></div>`).join('')}</div>${dots(n)}
        <div class="c1-fb" aria-live="polite"></div>
        <div class="btns"><button class="btn primary" data-a="check">Check</button><button class="btn" data-a="reset">Clear</button></div></div>`;
    const $ = s => el.querySelector(s), rows = [...el.querySelectorAll('.c1-row')];
    function draw() {
      const states = rows.map(r => { const sel = r.querySelector('select').value; return checked && sel ? (sel === items[+r.dataset.v].cat ? 'right' : 'wrong') : ''; });
      rows.forEach((r, k) => { r.classList.toggle('right', states[k] === 'right'); r.classList.toggle('wrong', states[k] === 'wrong'); });
      paintDots(el, states);
      const ok = states.filter(s => s === 'right').length, st = $('.stable');
      st.className = 'stable ' + (checked && ok === n ? 'ok' : 'bad');
      st.textContent = checked ? (ok === n ? 'All matched' : `${ok} of ${n} correct`) : '';
      const firstWrong = rows.find((r, k) => states[k] === 'wrong');
      $('.c1-fb').textContent = checked && firstWrong && items[+firstWrong.dataset.v].why ? 'Hint: ' + items[+firstWrong.dataset.v].why : '';
      if (checked && ok === n) markDone(el);
    }
    rows.forEach(r => r.querySelector('select').addEventListener('change', () => { checked = false; draw(); }));
    $('[data-a=check]').onclick = () => { checked = true; draw(); };
    $('[data-a=reset]').onclick = () => { rows.forEach(r => (r.querySelector('select').value = '')); checked = false; draw(); };
    draw();
    return { redraw() {} };
  };
})();
