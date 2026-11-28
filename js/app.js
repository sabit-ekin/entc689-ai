/* Course site: lecture registry, router, notes/slides, classroom tools, presenter view,
   search, glossary, progress, print/save, pen dock, feedback wiring. */
(function () {
  'use strict';

  /* ===== lecture list: add one line per lecture (see the authoring guide) ===== */
  const COURSE = { start: new Date(2027, 0, 18), firstClass: 'January 20, 2027', term: 'Spring 2027' };
  // Chapters, numbered in order. w = [first week, last week] from the syllabus.
  const LECTURES = [
    { n: 1, w: [1, 1], title: 'Foundations of AI, ML, generative AI and tools', topics: 'AI vs ML vs DL vs generative AI · responsible AI · prompt engineering · Hugging Face · coding and agentic tools' },
    { n: 2, review: true, week: 'Review', title: 'Linear algebra and probability refreshers', topics: 'Vectors, matrices, eigenvalues · derivatives and gradients · probability, expectation, variance, common distributions' },
    { n: 3, w: [2, 2], title: 'Machine learning fundamentals', topics: 'Types of ML · ML pipeline and data · training, validation, testing, generalization' },
    { n: 4, w: [3, 4], title: 'Supervised machine learning', file: 'lectures/l4.html', topics: 'Linear and logistic regression · loss functions and gradient descent · k-NN, decision trees, random forests · XGBoost, SVM, naive Bayes · model comparison and evaluation', desc: 'Starts with how a model learns by stepping downhill on its loss: the update rule, choosing the learning rate, momentum, and an auto-graded exercise.' },
    { n: null, week: 'After W4', title: 'Exam 1 · Machine learning', exam: true },
    { n: 5, w: [5, 6], title: 'Unsupervised machine learning', topics: 'k-means, hierarchical clustering, DBSCAN, Gaussian mixtures · association rules · PCA, t-SNE, UMAP · anomaly detection' },
    { n: 6, w: [7, 7], title: 'Neural network fundamentals', topics: 'Perceptrons and MLPs · activation and loss functions · forward propagation' },
    { n: 7, w: [8, 8], title: 'Neural network training', file: 'lectures/l5.html', due: 'Project proposal (Fri, W8)', topics: 'Backpropagation · batch, stochastic and mini-batch GD · epochs and learning curves', desc: 'Why deep learning looks at a handful of examples per step: mini-batches, gradient noise and learning-rate schedules.' },
    { n: 8, w: [9, 9], title: 'Deep learning optimization', topics: 'Vanishing/exploding gradients · initialization and regularization · momentum, RMSProp, Adam, schedules' },
    { n: 9, w: [10, 10], title: 'Generalization and model selection', topics: 'Bias–variance · over/underfitting · double descent · cross-validation' },
    { n: 10, w: [11, 11], title: 'Deep learning architectures', topics: 'CNNs · RNNs, LSTMs, GRUs · graph neural networks' },
    { n: null, week: 'After W11', title: 'Exam 2 · Deep learning', exam: true },
    { n: 11, w: [12, 12], title: 'Transformers and LLMs I', topics: 'Tokenization and embeddings · positional encoding · self-attention (Q, K, V)' },
    { n: 12, w: [13, 13], title: 'Transformers and LLMs II', topics: 'Multi-head attention · encoder/decoder models · LLM pretraining and fine-tuning' },
    { n: 13, w: [14, 14], title: 'Modern AI models', topics: 'VAEs, GANs, diffusion models · multimodal and agentic AI' },
    { n: null, week: 'After W14', title: 'Exam 3 · Advanced techniques', exam: true },
    { n: 14, w: [15, 15], title: 'Project development', due: 'Final project', topics: 'Model implementation and evaluation · application development' },
    { n: 15, w: [16, 16], title: 'Final presentations and wrap-up', due: 'Presentations', topics: 'Project showcase · future learning and careers in generative AI' }
  ];
  LECTURES.forEach(l => { if (l.w) l.week = l.w[0] === l.w[1] ? 'W' + l.w[0] : 'W' + l.w[0] + '–' + l.w[1]; });
  // Week number today (1 = week of Jan 18, 2027). Spring break is not accounted for; adjust if needed.
  const weekNow = Math.floor((Date.now() - COURSE.start.getTime()) / (7 * 864e5)) + 1;
  const withFiles = LECTURES.filter(l => l.file);
  const featured = withFiles.find(l => l.w[1] >= Math.max(weekNow, 1)) || withFiles[withFiles.length - 1];
  const weeksText = l => (l.w[0] === l.w[1] ? 'Week ' + l.w[0] : 'Weeks ' + l.w[0] + '–' + l.w[1]);
  const isNowCh = l => l.w && weekNow >= l.w[0] && weekNow <= l.w[1];
  const G = window.GD, $ = id => document.getElementById(id), root = document.documentElement;
  const motion = () => !G.reducedMotion();
  const esc = s => String(s == null ? '' : s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const lecByN = n => LECTURES.find(l => l.n === n);
  const current = featured;

  /* ===== progress (this browser) ===== */
  const PKEY = 'course-progress-v1';
  let prog = {};
  try { prog = JSON.parse(localStorage.getItem(PKEY) || '{}') || {}; } catch (e) { prog = {}; }
  window.Progress = {
    mark(kind, id) { prog[kind] = prog[kind] || {}; if (prog[kind][id]) return; prog[kind][id] = Date.now(); try { localStorage.setItem(PKEY, JSON.stringify(prog)); } catch (e) { /* ignore */ } renderHome(); },
    has(kind, id) { return !!(prog[kind] && prog[kind][id]); }
  };

  /* ===== saving files ===== */
  let downloadsCap = null;
  if (window.claude && window.claude.use) window.claude.use('downloads').then(d => { downloadsCap = d; }).catch(() => {});
  window.CourseSave = async function (filename, text, type) {
    if (downloadsCap) { try { await downloadsCap.save({ filename, data: new Blob([text], { type: type || 'text/plain' }) }); return; } catch (e) { /* declined or failed */ return; } }
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([text], { type: type || 'text/plain' }));
    a.download = filename; document.body.appendChild(a); a.click();
    setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 1000);
  };

  /* ===== lecture files ===== */
  const cache = {};
  const fetchLecture = l => (cache[l.n] = cache[l.n] || fetch(l.file + '?v=' + (window.SITE_VERSION || '')).then(r => { if (!r.ok) throw new Error(r.status); return r.text(); }));
  function parseMeta(html) {
    const m = html.match(/<script type="application\/json" class="lecture-meta">([\s\S]*?)<\/script>/);
    try { return m ? JSON.parse(m[1]) : {}; } catch (e) { return {}; }
  }

  /* ===== state ===== */
  let view = 'home', slides = false, lecN = null, units = [], cur = 0, meta = {};
  const instances = new Map();   // element -> widget instance
  const ctx = { instanceOf: el => (el ? instances.get(el) : null) };
  function initWidgets(scope) {
    scope.querySelectorAll('[data-widget]').forEach(el => {
      if (instances.has(el)) return;
      const f = window.Widgets && window.Widgets[el.dataset.widget];
      if (!f) { el.innerHTML = '<div class="soon-note">This simulation could not load.</div>'; return; }
      try { instances.set(el, f(el, ctx) || { redraw() {} }); } catch (e) { console.error(e); el.innerHTML = '<div class="soon-note">This simulation failed to start.</div>'; }
    });
  }
  function destroyWidgets(scope) {
    [...instances.keys()].forEach(el => { if (!scope || scope.contains(el)) { const i = instances.get(el); try { i.destroy && i.destroy(); } catch (e) { /* ignore */ } instances.delete(el); } });
  }
  const redrawIn = scope => instances.forEach((inst, el) => { if (scope.contains(el)) { try { inst.redraw(); } catch (e) { /* ignore */ } } });

  /* ===== router ===== */
  const VIEWS = ['home', 'lecture', 'lab', 'glossary', 'guide', 'presenter', 'vote', 'feedback'];
  async function route() {
    const h = location.hash || '#home';
    let m;
    closeMenus();
    if ((m = h.match(/^#lecture-(\d+)(-slides)?$/))) { await showLecture(+m[1], !!m[2]); return; }
    if ((m = h.match(/^#presenter-(\d+)$/))) { setView('presenter'); startPresenter(+m[1]); return; }
    if ((m = h.match(/^#vote-([\w-]+)$/))) { setView('vote'); startVote(m[1]); return; }
    const v = h.slice(1);
    setView(VIEWS.includes(v) ? v : 'home');
  }
  function setView(v) {
    view = v;
    if (v !== 'lecture') { slides = false; root.classList.remove('slides'); }
    VIEWS.forEach(x => { const el = $('v-' + x); if (el) el.hidden = x !== v; });
    document.querySelectorAll('[data-nav]').forEach(a => { a.toggleAttribute('aria-current', a.dataset.nav === v); if (a.dataset.nav === v) a.setAttribute('aria-current', 'page'); });
    $('dock').hidden = v !== 'lecture';
    $('spk').hidden = !(slides && spkOn);
    if (v === 'home') { renderHome(); heroKick(); }
    if (v === 'lab') { initWidgets($('v-lab')); requestAnimationFrame(() => redrawIn($('v-lab'))); }
    if (v === 'glossary') renderGlossary();
    if (v === 'feedback') Feedback.renderPage($('v-feedback'), LECTURES);
    if (v !== 'lecture') window.scrollTo(0, 0);
  }
  window.addEventListener('hashchange', route);

  /* ===== lecture view ===== */
  async function showLecture(n, asSlides) {
    const l = lecByN(n);
    setView('lecture');
    slides = asSlides; root.classList.toggle('slides', slides);
    $('mNotes').href = '#lecture-' + n; $('mSlides').href = '#lecture-' + n + '-slides';
    $('mNotes').toggleAttribute('aria-current', !slides); $('mSlides').toggleAttribute('aria-current', slides);
    document.querySelectorAll('.seg [aria-current]').forEach(a => a.setAttribute('aria-current', 'page'));
    $('crumb').innerHTML = `<a href="#home">Home</a> / Chapter ${n}${l ? ' · ' + esc(l.title) : ''}`;
    renderSideNav(n);
    if (lecN !== n) {
      lecN = n; destroyWidgets($('chap')); $('chap').innerHTML = '';
      if (!l || !l.file) { $('chap').innerHTML = `<section class="unit" data-id="soon-${n}" data-title="Coming soon"><h2>Chapter ${n}${l ? ': ' + esc(l.title) : ''}</h2><p>These notes are not published yet.</p></section>`; meta = {}; }
      else {
        $('chap').innerHTML = '<div class="soon-note">Loading lecture…</div>';
        try {
          const html = await fetchLecture(l);
          if (lecN !== n) return;
          meta = parseMeta(html);
          $('chap').innerHTML = html;
        } catch (e) { $('chap').innerHTML = '<div class="soon-note">This lecture could not be loaded.</div>'; meta = {}; }
      }
      units = [...$('chap').querySelectorAll('.unit')];
      setupLecture(l);
      try { cur = +(sessionStorage.getItem('slide-' + n) || 0) || 0; } catch (e) { cur = 0; }
      if (cur >= units.length) cur = 0;
    }
    if (slides) { sizeStage(); show(cur, 'keep'); }
    else { units.forEach(u => u.classList.remove('cur')); }
    requestAnimationFrame(() => { redrawIn($('chap')); Ink.redrawAll(); });
    syncDock();
  }

  // Outline: chapter (h1 title unit) > section (h2) > subsection (h3.sub). Numbers are filled in automatically.
  function numberHeadings(chNum) {
    let sec = 0, sub = 0;
    units.forEach(u => {
      const h2 = u.querySelector(':scope > h2'), h3 = u.querySelector(':scope > h3.sub');
      let no = '';
      if (h2) { sec++; sub = 0; no = chNum + '.' + sec; u.dataset.level = '1'; }
      else if (h3) { sub++; no = chNum + '.' + (sec || 1) + '.' + sub; u.dataset.level = '2'; }
      const h = h2 || h3;
      if (!h) return;
      let span = h.querySelector('.no');
      if (!span) { span = document.createElement('span'); span.className = 'no'; h.prepend(span); }
      span.textContent = no;
      u.dataset.no = no;
    });
  }
  function setupLecture(l) {
    const chap = $('chap');
    if (l && l.n) numberHeadings(l.n);
    // code cells and exercises
    chap.querySelectorAll('.cell[data-cell]').forEach(el => {
      const plot = el.dataset.plot === 'gd';
      let path = null, note = 'Run the code to draw its path here.';
      const drawRun = () => {
        const cv = el.querySelector('.runmap'); if (!cv || !cv.offsetParent) return;
        const c = { low: G.css('--c-low'), high: G.css('--c-high'), line: G.css('--c-line') };
        const A = G.fit(cv, 1.45), m = G.mapper(G.VIEW, A.w, A.h);
        G.contour(A.ctx, A.w, A.h, A.dpr, c); G.drawStar(A.ctx, m, G.css('--ink'));
        if (path && path.length) G.drawPath(A.ctx, m, path.filter(p => Math.abs(p.w) < 50 && Math.abs(p.b) < 50), null, G.css('--maroon-ink'), { width: 2.4 });
        else { A.ctx.fillStyle = G.css('--ink-2'); A.ctx.font = '600 12px ' + G.css('--ui'); A.ctx.fillText(note, 10, A.h - 10); }
      };
      const api = PyCell.mountCell(el, plot ? {
        plotCanvas: true,
        onResult(r) {
          path = null;
          if (r && r.ws && r.bs && r.ws.length) path = Array.from(r.ws, (w, i) => ({ w: +w, b: +r.bs[i], L: 0 })).filter(p => isFinite(p.w) && isFinite(p.b));
          else note = r ? 'No ws / bs lists found, so there is no path to draw.' : 'Run the code to draw its path here.';
          drawRun();
        },
        onReset() { path = null; note = 'Run the code to draw its path here.'; drawRun(); }
      } : {});
      instances.set(el, { redraw: drawRun, onSlide: drawRun, code: api });
    });
    chap.querySelectorAll('.exercise[data-ex]').forEach(el => {
      const api = PyCell.mountExercise(el);
      const sol = document.createElement('div'); sol.className = 'print-sol';
      sol.innerHTML = '<div class="mini">Solution</div><pre><code></code></pre>';
      sol.querySelector('code').innerHTML = PyCell.highlight(el.dataset.solution || '');
      el.appendChild(sol);
      instances.set(el, { redraw() {}, ex: api });
    });
    const f3 = a => a.map(v => v.toFixed(4)).join(', ');
    chap.querySelectorAll('.course-py').forEach(p => (p.textContent = coursePy()));
    initWidgets(chap);
    // math
    const mj = window.MathJax;
    if (mj && mj.startup && mj.startup.promise) mj.startup.promise.then(() => mj.typesetPromise([chap])).then(() => { Ink.redrawAll(); redrawIn(chap); }).catch(() => {});
    // ink + feedback
    Ink.attach(units);
    Feedback.attach(units, l || { n: lecN, title: '' });
    // reading progress: last section seen in notes
    const last = units[units.length - 1];
    if (last && l && l.file) {
      const io = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting && !slides) { Progress.mark('read', String(l.n)); io.disconnect(); } }), { threshold: 0.3 });
      io.observe(last);
    }
    // section TOC observer
    const toc = $('toc');
    if (toc) {
      const links = [...toc.querySelectorAll('a')];
      const io2 = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) links.forEach(a => a.classList.toggle('on', a.dataset.u === e.target.dataset.id)); }), { rootMargin: '-15% 0px -75% 0px' });
      units.forEach(u => io2.observe(u));
    }
    renderSideNav(lecN);
  }
  function coursePy() {
    const f = a => a.map(v => v.toFixed(4)).join(', ');
    return `"""Data used in the AI & ML lecture notes."""\nimport numpy as np\n\nx = np.array([${f(G.data.x)}])\ny = np.array([${f(G.data.y)}])\n`;
  }

  function renderSideNav(n) {
    const parts = [['Introduction', [1, 2]], ['Machine learning', [3, 4, 5]], ['Deep learning', [6, 7, 8, 9, 10]], ['Generative AI', [11, 12, 13]], ['Projects', [14, 15]]];
    $('sideNav').innerHTML = parts.map(([p, ns]) => `<div class="m">${p}</div>` + ns.map(k => {
      const l = lecByN(k); if (!l) return '';
      const isCur = k === n, done = Progress.has('read', String(k));
      let s = `<a href="#lecture-${k}${slides ? '-slides' : ''}" class="${isCur ? 'cur' : ''} ${l.file ? '' : 'lock'}" ${isCur ? 'aria-current="page"' : ''}><span>${k}</span>${esc(l.title)}${done ? ' ✓' : ''}</a>`;
      if (isCur && units.length) s += '<div class="toc" id="toc">' + units.filter(u => u.dataset.no).map(u => `<a href="#" class="lv${u.dataset.level}" data-u="${esc(u.dataset.id)}"><span class="tn">${esc(u.dataset.no)}</span>${esc(u.dataset.title)}</a>`).join('') + '</div>';
      return s;
    }).join('')).join('');
    $('sideNav').querySelectorAll('.toc a').forEach(a => a.addEventListener('click', e => {
      e.preventDefault();
      const i = units.findIndex(u => u.dataset.id === a.dataset.u);
      if (slides) show(i, 'all'); else units[i].scrollIntoView({ behavior: motion() ? 'smooth' : 'auto' });
    }));
  }

  /* ===== slides ===== */
  let spkOn = false;
  function sizeStage() {
    const bar = document.querySelector('.lecbar').offsetHeight;
    const availW = document.querySelector('.stagewrap').clientWidth || innerWidth - 32;
    root.style.setProperty('--sw', Math.max(280, Math.min(availW, (innerHeight - bar - 28) * 16 / 9)) + 'px');
  }
  const frags = u => [...u.querySelectorAll('.f')];
  const unitInsts = u => [...instances.entries()].filter(([el]) => u.contains(el)).map(([, i]) => i);
  const autoFirst = u => unitInsts(u).some(i => i.autoFirst);
  function show(i, mode) {
    if (!units.length) return;
    cur = Math.max(0, Math.min(units.length - 1, i));
    units.forEach((u, k) => u.classList.toggle('cur', k === cur));
    const u = units[cur], fs = frags(u);
    if (mode !== 'keep') fs.forEach((f, k) => f.classList.toggle('shown', mode === 'all' || k < (mode || 0)));
    if (autoFirst(u) && fs.length && !fs.some(f => f.classList.contains('shown'))) fs[0].classList.add('shown');
    $('sCount').textContent = `${cur + 1} / ${units.length}`;
    $('spk').innerHTML = '<b>Speaker notes · </b>' + ((u.querySelector('.speaker') || {}).innerHTML || '—');
    try { sessionStorage.setItem('slide-' + lecN, String(cur)); } catch (e) { /* ignore */ }
    if (cur === units.length - 1 && lecN) Progress.mark('read', String(lecN));
    onSlide(u); broadcast();
    requestAnimationFrame(() => Ink.redrawAll());
  }
  function onSlide(u) { unitInsts(u).forEach(i => { try { (i.onSlide || i.redraw).call(i, u); } catch (e) { /* ignore */ } }); }
  function next() {
    if (!slides) return;
    const hid = frags(units[cur]).filter(f => !f.classList.contains('shown'));
    if (hid.length) { hid[0].classList.add('shown'); onSlide(units[cur]); broadcast(); }
    else if (cur < units.length - 1) show(cur + 1, 0);
  }
  function prev() {
    if (!slides) return;
    const shown = frags(units[cur]).filter(f => f.classList.contains('shown'));
    if (shown.length > (autoFirst(units[cur]) ? 1 : 0)) { shown[shown.length - 1].classList.remove('shown'); onSlide(units[cur]); broadcast(); }
    else if (cur > 0) show(cur - 1, 'all');
  }
  $('sNext').onclick = next; $('sPrev').onclick = prev;
  $('sNotes').onclick = () => { spkOn = !spkOn; $('sNotes').setAttribute('aria-pressed', String(spkOn)); $('spk').hidden = !spkOn; };
  function overview() {
    const o = $('over');
    if (o.hidden) {
      $('og').innerHTML = units.map((u, k) => `<button data-k="${k}" class="${k === cur ? 'cur' : ''}"><span>${k + 1}</span>${esc(u.dataset.title)}</button>`).join('');
      $('og').querySelectorAll('button').forEach(b => (b.onclick = () => { o.hidden = true; show(+b.dataset.k, 'all'); }));
    }
    o.hidden = !o.hidden;
  }
  $('sOver').onclick = overview;
  $('sFull').onclick = () => { const p = document.fullscreenElement ? document.exitFullscreen() : root.requestFullscreen && root.requestFullscreen(); if (p && p.catch) p.catch(() => {}); };
  let tx = null;
  $('chap').addEventListener('touchstart', e => { tx = (!slides || Ink.tool || e.target.closest('input, button, canvas, textarea, select, .ed, .console, a')) ? null : e.touches[0].clientX; }, { passive: true });
  $('chap').addEventListener('touchend', e => { if (tx == null) return; const dx = e.changedTouches[0].clientX - tx; if (Math.abs(dx) > 60) (dx < 0 ? next : prev)(); tx = null; });

  /* ===== presenter view (second window, same computer) ===== */
  let chan = null;
  try { chan = new BroadcastChannel('course-present'); } catch (e) { chan = null; }
  function broadcast() {
    if (!chan || !slides || !units.length) return;
    const u = units[cur], fs = frags(u);
    chan.postMessage({ type: 'state', lec: lecN, cur, total: units.length, shown: fs.filter(f => f.classList.contains('shown')).length, frags: fs.length });
  }
  if (chan) chan.onmessage = e => {
    const d = e.data || {};
    if (d.type === 'cmd' && view === 'lecture' && slides && d.lec === lecN) { if (d.cmd === 'next') next(); else if (d.cmd === 'prev') prev(); else if (d.cmd === 'hello') broadcast(); }
    if (d.type === 'state' && view === 'presenter') presenterState(d);
  };
  $('sPresenter').onclick = () => {
    const url = location.href.split('#')[0] + '#presenter-' + lecN;
    const w = window.open(url, 'course-presenter', 'width=1100,height=700');
    if (!w) { $('sPresenter').textContent = 'Allow pop-ups, or open #presenter-' + lecN; }
  };
  let pT0 = Date.now(), pPaused = 0, pRun = true, pTimer = 0, pUnits = [], pLec = null;
  async function startPresenter(n) {
    pLec = n; const l = lecByN(n);
    if (l && l.file) {
      try {
        const html = await fetchLecture(l);
        const d = new DOMParser().parseFromString(html, 'text/html');
        pUnits = [...d.querySelectorAll('.unit')].map(u => ({ title: u.dataset.title, notes: (u.querySelector('.speaker') || {}).innerHTML || '' }));
      } catch (e) { pUnits = []; }
    }
    $('pLink').textContent = 'Keep the slides window open on the projector. This window controls it.';
    clearInterval(pTimer);
    pTimer = setInterval(() => {
      const s = Math.floor(((pRun ? Date.now() : pPaused) - pT0) / 1000);
      $('pClock').textContent = String(Math.floor(s / 60)).padStart(2, '0') + ':' + String(s % 60).padStart(2, '0');
      $('pTime').textContent = 'Clock ' + new Date().toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' });
    }, 500);
    if (chan) chan.postMessage({ type: 'cmd', cmd: 'hello', lec: n });
  }
  function presenterState(d) {
    if (d.lec !== pLec) return;
    const u = pUnits[d.cur] || {}, nx = pUnits[d.cur + 1];
    $('pCur').textContent = (d.cur + 1) + ' · ' + (u.title || '');
    $('pFr').textContent = d.frags ? `· step ${d.shown} of ${d.frags}` : '';
    $('pNotes2').innerHTML = u.notes || '<span style="color:var(--ink-2)">No speaker notes for this slide.</span>';
    $('pNext').textContent = d.shown < d.frags ? 'Next step on this slide' : (nx ? (d.cur + 2) + ' · ' + nx.title : 'End of lecture');
  }
  $('pFwd').onclick = () => chan && chan.postMessage({ type: 'cmd', cmd: 'next', lec: pLec });
  $('pPrev').onclick = () => chan && chan.postMessage({ type: 'cmd', cmd: 'prev', lec: pLec });
  $('pStart').onclick = () => { if (pRun) { pPaused = Date.now(); pRun = false; $('pStart').textContent = 'Resume'; } else { pT0 += Date.now() - pPaused; pRun = true; $('pStart').textContent = 'Pause'; } };
  $('pReset').onclick = () => { pT0 = Date.now(); pPaused = pT0; };

  /* ===== vote page ===== */
  function startVote(pid) {
    const box = $('voteBox');
    let ch;
    try { ch = new BroadcastChannel('course-poll'); } catch (e) { box.textContent = 'This browser cannot join the poll.'; return; }
    box.innerHTML = '<p>Connecting to the poll… Keep the lecture slides open in another window.</p>';
    ch.onmessage = e => {
      const d = e.data || {};
      if (d.info !== pid) return;
      box.innerHTML = `<div class="pk">Class poll</div><h2 class="pq" style="font-size:1.3em">${d.q}</h2>` + d.opts.map((o, k) => `<button data-k="${k}">${String.fromCharCode(65 + k)}. ${esc(o)}</button>`).join('') + '<p class="pstatus" id="vStat"></p>';
      box.querySelectorAll('button').forEach(b => (b.onclick = () => { ch.postMessage({ poll: pid, k: +b.dataset.k }); box.querySelectorAll('button').forEach(x => (x.disabled = true)); b.classList.add('sent'); $('vStat').textContent = 'Vote recorded. Thank you!'; }));
    };
    ch.postMessage({ ask: pid });
    setTimeout(() => ch.postMessage({ ask: pid }), 800);
  }

  /* ===== classroom tools ===== */
  const blank = $('blank'), spot = $('spot'), timerEl = $('timer');
  function toggleBlank(white) { const on = blank.hidden || blank.classList.contains('white') !== !!white; blank.hidden = !on; blank.classList.toggle('white', !!white); }
  blank.onclick = () => (blank.hidden = true);
  function toggleSpot() { spot.hidden = !spot.hidden; }
  document.addEventListener('pointermove', e => { if (!spot.hidden) { spot.style.setProperty('--x', e.clientX + 'px'); spot.style.setProperty('--y', e.clientY + 'px'); } });
  let tEnd = 0, tInt = 0;
  function startTimer(min) {
    clearInterval(tInt);
    if (!min) { timerEl.hidden = true; return; }
    tEnd = Date.now() + min * 60000; timerEl.hidden = false; timerEl.classList.remove('done');
    const tick = () => { const s = Math.max(0, Math.round((tEnd - Date.now()) / 1000)); timerEl.textContent = Math.floor(s / 60) + ':' + String(s % 60).padStart(2, '0'); if (!s) { timerEl.classList.add('done'); timerEl.textContent = 'Time!'; clearInterval(tInt); } };
    tick(); tInt = setInterval(tick, 250);
  }
  timerEl.onclick = () => startTimer(0);
  document.querySelectorAll('[data-tool]').forEach(b => (b.onclick = () => {
    const t = b.dataset.tool; closeMenus();
    if (t === 'blank') toggleBlank(false); else if (t === 'white') toggleBlank(true); else if (t === 'spot') toggleSpot();
    else if (t === 'toff') startTimer(0); else startTimer(+t.slice(1));
  }));

  /* ===== menus ===== */
  function menu(btn, box) {
    btn.addEventListener('click', e => { e.stopPropagation(); const open = box.hidden; closeMenus(); box.hidden = !open; btn.setAttribute('aria-expanded', String(open)); });
    box.addEventListener('click', e => e.stopPropagation());
  }
  function closeMenus() { [['sTools', 'toolsMenu'], ['psBtn', 'psMenu']].forEach(([b, m]) => { $(m).hidden = true; $(b).setAttribute('aria-expanded', 'false'); }); }
  menu($('sTools'), $('toolsMenu')); menu($('psBtn'), $('psMenu'));
  document.addEventListener('click', closeMenus);

  /* ===== print & save ===== */
  async function doPrint(kind) {
    closeMenus();
    root.classList.add('printing');
    root.classList.toggle('print-slides', kind === 'slides');
    root.classList.toggle('print-no-ink', !$('pInk').checked);
    root.classList.toggle('print-no-code', !$('pCode').checked);
    root.classList.toggle('print-solutions', $('pSol').checked);
    const wasSlides = slides;
    if (kind === 'slides') { root.classList.add('slides'); slides = true; units.forEach(u => u.classList.add('cur')); }
    else { root.classList.remove('slides'); }
    document.querySelectorAll('.reveal-target').forEach(t => t.classList.add('was-' + (t.classList.contains('revealed') ? 'open' : 'closed'), 'revealed'));
    const pageStyle = document.createElement('style');
    pageStyle.textContent = kind === 'slides' ? '@page { size: landscape; margin: 10mm; }' : '@page { margin: 16mm; }';
    document.head.appendChild(pageStyle);
    await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
    redrawIn($('chap')); Ink.redrawAll();
    await new Promise(r => setTimeout(r, 120));
    const restore = () => {
      root.classList.remove('printing', 'print-slides', 'print-no-ink', 'print-no-code', 'print-solutions');
      document.querySelectorAll('.reveal-target').forEach(t => { if (t.classList.contains('was-closed')) t.classList.remove('revealed'); t.classList.remove('was-open', 'was-closed'); });
      pageStyle.remove();
      slides = wasSlides; root.classList.toggle('slides', slides);
      if (slides) show(cur, 'keep'); else units.forEach(u => u.classList.remove('cur'));
      requestAnimationFrame(() => { redrawIn($('chap')); Ink.redrawAll(); });
    };
    window.addEventListener('afterprint', restore, { once: true });
    try { window.print(); } catch (e) { /* blocked */ }
    setTimeout(() => { if (root.classList.contains('printing')) restore(); }, 1500);
  }
  $('pNotes').onclick = () => doPrint('notes');
  $('pSlides').onclick = () => doPrint('slides');

  // Build a Jupyter notebook from the lecture source.
  async function notebook() {
    const l = lecByN(lecN); if (!l || !l.file) return;
    const d = new DOMParser().parseFromString(await fetchLecture(l), 'text/html');
    const md = s => ({ cell_type: 'markdown', metadata: {}, source: s.split(/(?<=\n)/) });
    const code = s => ({ cell_type: 'code', metadata: {}, execution_count: null, outputs: [], source: s.replace(/\s+$/, '').split(/(?<=\n)/) });
    const tex = el => el.textContent.replace(/\\\(|\\\)/g, '$').replace(/\s+\n/g, '\n').replace(/[ \t]+/g, ' ').trim();
    const cells = [md(`# Chapter ${l.n}: ${l.title}\n\nENTC 689 · From Machine Learning to Modern AI. Run the first cell once to create \`course.py\` with the lecture's data.`), code('%%writefile course.py\n' + coursePy())];
    d.querySelectorAll('.unit').forEach(u => {
      const h = u.querySelector('h1, h2, h3.sub');
      const parts = [];
      if (h) parts.push(({ H1: '# ', H2: '## ', H3: '### ' })[h.tagName] + h.textContent.trim());
      u.querySelectorAll(':scope > p, :scope > .eq, :scope > ul, :scope > .box, :scope > .goals').forEach(el => {
        if (el.matches('ul')) parts.push([...el.querySelectorAll('li')].map(li => '- ' + tex(li)).join('\n'));
        else parts.push(tex(el));
      });
      cells.push(md(parts.filter(Boolean).join('\n\n')));
      u.querySelectorAll('.cell script[type="text/x-python"]').forEach(s => cells.push(code(s.textContent.replace(/^\n/, ''))));
      u.querySelectorAll('.exercise').forEach(ex => {
        cells.push(md('#### ' + (ex.dataset.title || 'Exercise') + '\n\n' + tex(ex.querySelector('.ex-q') || ex)));
        const st = ex.querySelector('script.starter'); if (st) cells.push(code(st.textContent.replace(/^\n/, '')));
      });
    });
    const nb = { cells, metadata: { kernelspec: { display_name: 'Python 3', language: 'python', name: 'python3' }, language_info: { name: 'python' } }, nbformat: 4, nbformat_minor: 5 };
    CourseSave(`lecture-${l.n}.ipynb`, JSON.stringify(nb, null, 1), 'application/x-ipynb+json');
  }
  function pyScript() {
    const l = lecByN(lecN); if (!l) return;
    const parts = [`# Chapter ${l.n}: ${l.title}\n# Code from the ENTC 689 lecture notes.\n# Needs course.py in the same folder (download it from the lecture page).\n`];
    units.forEach(u => {
      const cells = [...u.querySelectorAll('.cell[data-default]')];
      cells.forEach(c => { const inst = instances.get(c); parts.push(`\n# %% ${u.dataset.title}\n` + (inst && inst.code ? inst.code.code : c.dataset.default)); });
    });
    CourseSave(`lecture-${l.n}.py`, parts.join('\n'), 'text/x-python');
  }
  $('dNb').onclick = () => { closeMenus(); notebook(); };
  $('dPy').onclick = () => { closeMenus(); pyScript(); };
  $('dCourse').onclick = () => { closeMenus(); CourseSave('course.py', coursePy(), 'text/x-python'); };

  /* ===== tooltips: symbols and glossary terms ===== */
  const tip = $('tip');
  function tipText(el) {
    const s = el.closest && el.closest('[class*="sym-"]');
    if (s && s.closest('#chap')) { const k = (s.getAttribute('class') || '').match(/sym-([\w]+)/); if (k && meta.symbols && meta.symbols[k[1]]) return meta.symbols[k[1]]; }
    const d = el.closest && el.closest('dfn');
    if (d) { const t = d.textContent.trim(), g = meta.glossary || {}; const key = Object.keys(g).find(k => k.toLowerCase() === t.toLowerCase()) || Object.keys(g).find(k => t.toLowerCase().startsWith(k.toLowerCase())); if (key) return key + ': ' + g[key]; }
    return null;
  }
  function showTip(el, x, y) {
    const t = tipText(el);
    if (!t || Ink.tool) { tip.hidden = true; return; }
    tip.textContent = t; tip.hidden = false;
    const r = tip.getBoundingClientRect();
    tip.style.left = Math.max(8, Math.min(innerWidth - r.width - 8, x + 12)) + 'px';
    tip.style.top = (y + 18 + r.height > innerHeight ? y - r.height - 12 : y + 18) + 'px';
  }
  $('chap').addEventListener('mouseover', e => showTip(e.target, e.clientX, e.clientY));
  $('chap').addEventListener('mousemove', e => { if (!tip.hidden) showTip(e.target, e.clientX, e.clientY); });
  $('chap').addEventListener('mouseout', () => (tip.hidden = true));
  $('chap').addEventListener('click', e => { if (tipText(e.target)) showTip(e.target, e.clientX, e.clientY); });
  window.addEventListener('scroll', () => (tip.hidden = true), { passive: true });

  /* ===== search ===== */
  let index = null;
  async function buildIndex() {
    if (index) return index;
    index = [];
    for (const l of LECTURES.filter(x => x.file)) {
      try {
        const d = new DOMParser().parseFromString(await fetchLecture(l), 'text/html');
        d.querySelectorAll('.unit').forEach((u, k) => {
          u.querySelectorAll('.speaker').forEach(s => s.remove());
          index.push({ lec: l, k, id: u.dataset.id, title: u.dataset.title, text: u.textContent.replace(/\\class\{[^}]*\}\{([^}]*)\}/g, '$1').replace(/\s+/g, ' ').trim() });
        });
        const g = parseMeta(await fetchLecture(l)).glossary || {};
        Object.entries(g).forEach(([t, def]) => index.push({ lec: l, k: -1, title: t + ' (glossary)', text: def, term: t }));
      } catch (e) { /* skip */ }
    }
    return index;
  }
  let sel = 0, results = [];
  async function runSearch(q) {
    const box = $('searchRes'); q = q.trim().toLowerCase();
    if (!q) { box.innerHTML = '<div class="search-empty">Type to search lecture text, code and glossary terms.</div>'; results = []; return; }
    const idx = await buildIndex(), words = q.split(/\s+/);
    results = idx.map(r => {
      const t = (r.title + ' ' + r.text).toLowerCase();
      if (!words.every(w => t.includes(w))) return null;
      return Object.assign({ score: words.reduce((s, w) => s + (r.title.toLowerCase().includes(w) ? 5 : 1), 0) }, r);
    }).filter(Boolean).sort((a, b) => b.score - a.score).slice(0, 20);
    sel = 0;
    box.innerHTML = results.length ? results.map((r, i) => {
      const t = r.text, p = t.toLowerCase().indexOf(words[0]), snip = (p > 40 ? '…' : '') + t.slice(Math.max(0, p - 40), p + 110) + '…';
      const mark = s => words.reduce((h, w) => h.replace(new RegExp('(' + w.replace(/[.*+?^${}()|[\]\\]/g, '\\$&') + ')', 'ig'), '<mark>$1</mark>'), esc(s));
      return `<a href="#lecture-${r.lec.n}" data-i="${i}" class="${i === 0 ? 'sel' : ''}"><b>${mark(r.title)}</b><small>Chapter ${r.lec.n} · ${mark(snip)}</small></a>`;
    }).join('') : '<div class="search-empty">No matches.</div>';
    box.querySelectorAll('a').forEach(a => (a.onclick = e => { e.preventDefault(); go(results[+a.dataset.i]); }));
  }
  async function go(r) {
    if (!r) return;
    closeSearch();
    if (r.k === -1) { location.hash = '#glossary'; return; }
    location.hash = '#lecture-' + r.lec.n;
    await showLecture(r.lec.n, false);
    const u = units.find(x => x.dataset.id === r.id);
    if (u) setTimeout(() => u.scrollIntoView({ behavior: motion() ? 'smooth' : 'auto' }), 80);
  }
  function openSearch() { $('search').hidden = false; $('searchIn').value = ''; runSearch(''); setTimeout(() => $('searchIn').focus(), 20); buildIndex(); }
  function closeSearch() { $('search').hidden = true; }
  $('searchBtn').onclick = openSearch;
  $('search').addEventListener('click', e => { if (e.target === $('search')) closeSearch(); });
  $('searchIn').addEventListener('input', e => runSearch(e.target.value));
  $('searchIn').addEventListener('keydown', e => {
    const as = [...$('searchRes').querySelectorAll('a')];
    if (e.key === 'Escape') closeSearch();
    else if (e.key === 'ArrowDown' || e.key === 'ArrowUp') { e.preventDefault(); sel = Math.max(0, Math.min(as.length - 1, sel + (e.key === 'ArrowDown' ? 1 : -1))); as.forEach((a, i) => a.classList.toggle('sel', i === sel)); }
    else if (e.key === 'Enter') { e.preventDefault(); go(results[sel]); }
  });

  /* ===== glossary page ===== */
  async function renderGlossary() {
    const rows = [];
    for (const l of LECTURES.filter(x => x.file)) {
      try { Object.entries(parseMeta(await fetchLecture(l)).glossary || {}).forEach(([t, d]) => rows.push({ t, d, l })); } catch (e) { /* skip */ }
    }
    rows.sort((a, b) => a.t.localeCompare(b.t));
    $('glossList').innerHTML = rows.map(r => `<div><b>${esc(r.t)}</b><span>${esc(r.d)}</span><a href="#lecture-${r.l.n}">Chapter ${r.l.n}</a></div>`).join('') || '<div>No terms yet.</div>';
  }

  /* ===== home ===== */
  function renderHome() {
    const l = current;
    $('wkLbl').textContent = weekNow < 1 ? `Sample chapter · Chapter ${l.n} · class starts ${COURSE.firstClass}` : (isNowCh(l) ? 'This week · Chapter ' + l.n : 'Coming up · Chapter ' + l.n) + ' · ' + weeksText(l);
    $('wkTitle').textContent = l.title;
    $('wkDesc').textContent = l.desc || '';
    $('wkChips').innerHTML = '<span class="chip m">simulations</span><span class="chip m">runnable Python</span><span class="chip">auto-graded exercise</span><span class="chip">slides</span>';
    $('wkNotes').href = '#lecture-' + l.n; $('wkSlides').href = '#lecture-' + l.n + '-slides';
    $('schedBody').innerHTML = LECTURES.map(x => {
      const read = x.n && Progress.has('read', String(x.n));
      const isNow = isNowCh(x);
      const status = x.review ? '<span class="st">Self-paced</span>' : isNow ? '<span class="st live">● This week</span>' : read ? '<span class="st read">✓ Read</span>' : x.file ? '<span class="st">Notes ready</span>' : x.w && x.w[1] < weekNow ? '<span class="st">Done</span>' : '<span class="st">Upcoming</span>';
      const chips = x.exam ? '<span class="chip due">exam</span>' : (x.file ? '<span class="chip">notes</span><span class="chip">slides</span><span class="chip m">Python</span>' : '<span class="chip">notes</span>') + (x.due ? `<span class="chip due">${esc(x.due)}</span>` : '');
      return `<tr class="${isNow ? 'now' : ''}${x.exam ? ' exam' : ''}"><td class="n">${x.week}</td><td class="tt">${x.file ? `<a href="#lecture-${x.n}">${esc(x.title)}</a>` : esc(x.title)}${x.topics ? `<div class="topics">${esc(x.topics)}</div>` : ''}</td><td><div class="chips">${chips}</div></td><td>${status}</td></tr>`;
    }).join('');
    const avail = LECTURES.filter(x => x.file);
    const nRead = avail.filter(x => Progress.has('read', String(x.n))).length;
    const exIds = ['l4-grad', 'l5-mbgrad'], nEx = exIds.filter(id => Progress.has('ex', id)).length;
    const pct = Math.round(100 * (nRead + nEx) / (avail.length + exIds.length));
    $('progBox').innerHTML = `<p style="margin:0;color:var(--ink-2)">${nRead} of ${avail.length} lectures read · ${nEx} of ${exIds.length} exercises passed</p><div class="prog"><i style="width:${pct}%"></i></div><p style="margin:8px 0 0;font-size:12px;color:var(--ink-2)">Saved in this browser.</p>`;
  }
  const flow = { parts: [], raf: 0 };
  const seed = () => ({ w: -1 + Math.random() * 5, b: -3 + Math.random() * 7.5, trail: [], age: 0 });
  for (let i = 0; i < 45; i++) flow.parts.push(seed());
  function flowFrame() {
    const cv = $('heroFlow');
    if (!cv.offsetParent) { flow.raf = 0; return; }
    const c = { low: G.css('--c-low'), high: G.css('--c-high'), line: G.css('--c-line') }, mc = G.css('--maroon-ink');
    const A = G.fit(cv), m = G.mapper(G.VIEW, A.w, A.h);
    G.contour(A.ctx, A.w, A.h, A.dpr, c);
    flow.parts.forEach((p, k) => {
      if (motion()) { const g = G.grad(p.w, p.b); p.w -= 0.005 * g[0]; p.b -= 0.005 * g[1]; p.age++; p.trail.push([p.w, p.b]); if (p.trail.length > 40) p.trail.shift(); if (p.age > 240) flow.parts[k] = seed(); }
      A.ctx.strokeStyle = mc; A.ctx.globalAlpha = 0.5; A.ctx.lineWidth = 1.5; A.ctx.beginPath();
      p.trail.forEach((q, i) => (i ? A.ctx.lineTo(m.x(q[0]), m.y(q[1])) : A.ctx.moveTo(m.x(q[0]), m.y(q[1])))); A.ctx.stroke();
      A.ctx.globalAlpha = 1; A.ctx.fillStyle = mc; A.ctx.beginPath(); A.ctx.arc(m.x(p.w), m.y(p.b), 2.5, 0, 7); A.ctx.fill();
    });
    G.drawStar(A.ctx, m, G.css('--ink'));
    flow.raf = motion() ? requestAnimationFrame(flowFrame) : 0;
  }
  if (!motion()) flow.parts.forEach(p => { for (let i = 0; i < 90; i++) { const g = G.grad(p.w, p.b); p.w -= 0.005 * g[0]; p.b -= 0.005 * g[1]; p.trail.push([p.w, p.b]); if (p.trail.length > 40) p.trail.shift(); } });
  const heroKick = () => { if (!flow.raf) requestAnimationFrame(flowFrame); };

  /* ===== pen dock ===== */
  Ink.init([], { mode: () => (slides ? 'slides' : 'notes'), onChange: syncDock });
  const dock = $('dock'), WIDTHS = [2.5, 5, 9];
  function syncDock() {
    const t = Ink.tool;
    $('tPen').setAttribute('aria-pressed', String(t === 'pen'));
    $('tHl').setAttribute('aria-pressed', String(t === 'hl'));
    $('tEr').setAttribute('aria-pressed', String(t === 'eraser'));
    dock.querySelectorAll('.sw').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.color === Ink.color)));
    $('inkW').querySelector('b').style.height = Math.round(Ink.width * 0.9 + 1) + 'px';
    $('inkW').setAttribute('aria-label', 'Pen width: ' + ['thin', 'medium', 'thick'][WIDTHS.indexOf(Ink.width)]);
    $('tUndo').disabled = !Ink.canUndo();
    $('tClear').setAttribute('aria-label', slides ? 'Clear ink on this slide' : 'Clear ink on this page');
  }
  const toggleTool = t => { Ink.setTool(Ink.tool === t ? null : t); if (Ink.tool) dock.classList.remove('closed'); };
  $('tPen').onclick = () => { if (Ink.tool) { Ink.setTool(null); dock.classList.add('closed'); } else { Ink.setTool('pen'); dock.classList.remove('closed'); } };
  $('tHl').onclick = () => toggleTool('hl');
  $('tEr').onclick = () => toggleTool('eraser');
  $('tUndo').onclick = () => Ink.undo();
  $('tClear').onclick = () => Ink.clear(slides ? [units[cur]] : null);
  $('inkW').onclick = () => Ink.setWidth(WIDTHS[(WIDTHS.indexOf(Ink.width) + 1) % WIDTHS.length]);
  dock.querySelectorAll('.sw').forEach(b => (b.onclick = () => { Ink.setColor(b.dataset.color); Ink.setTool('pen'); dock.classList.remove('closed'); }));

  /* ===== keyboard ===== */
  document.addEventListener('keydown', e => {
    const tgt = e.target;
    if (tgt && tgt.closest && tgt.closest('input, textarea, select, [contenteditable]')) return;
    if (e.altKey) return;
    const k = e.key;
    if (k === '/' && !e.metaKey && !e.ctrlKey && view !== 'presenter') { e.preventDefault(); openSearch(); return; }
    if (view === 'presenter') { if (k === 'ArrowRight' || k === ' ' || k === 'PageDown') { e.preventDefault(); $('pFwd').click(); } else if (k === 'ArrowLeft' || k === 'PageUp') { e.preventDefault(); $('pPrev').click(); } return; }
    if (view !== 'lecture') return;
    if ((e.metaKey || e.ctrlKey) && (k === 'z' || k === 'Z')) { e.preventDefault(); Ink.undo(); return; }
    if (e.metaKey || e.ctrlKey) return;
    if (slides) {
      if (k === 'ArrowRight' || k === 'PageDown' || k === ' ') { e.preventDefault(); next(); return; }
      if (k === 'ArrowLeft' || k === 'PageUp') { e.preventDefault(); prev(); return; }
      if (k === 'n' || k === 'N') return $('sNotes').click();
      if (k === 'o' || k === 'O') return overview();
      if (k === 'f' || k === 'F') return $('sFull').click();
      if (k === 'b' || k === 'B' || k === '.') return toggleBlank(false);
      if (k === 'w' || k === 'W') return toggleBlank(true);
      if (k === 'l' || k === 'L') return toggleSpot();
      if (k === 't' || k === 'T') return startTimer(timerEl.hidden ? 2 : 0);
    }
    if (k === 'p' || k === 'P') $('tPen').click();
    else if (k === 'h' || k === 'H') $('tHl').click();
    else if (k === 'e' || k === 'E') $('tEr').click();
    else if (k === 'z' || k === 'Z') Ink.undo();
    else if (k === 'c' || k === 'C') $('tClear').click();
    else if (k === 'Escape') { if (!blank.hidden) blank.hidden = true; else if (!spot.hidden) spot.hidden = true; else if (Ink.tool) { Ink.setTool(null); dock.classList.add('closed'); } }
  });

  /* ===== feedback ===== */
  Feedback.onChange(() => { if (view === 'feedback') Feedback.renderPage($('v-feedback'), LECTURES); });
  Feedback.connect();

  /* ===== redraw plumbing ===== */
  let rT = 0;
  window.addEventListener('resize', () => { clearTimeout(rT); rT = setTimeout(() => { if (slides) sizeStage(); if (view === 'lecture') redrawIn($('chap')); if (view === 'lab') redrawIn($('v-lab')); Ink.redrawAll(); }, 60); });
  G.onTheme(() => setTimeout(() => { redrawIn(document.body); Ink.redrawAll(); }, 40));
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(() => { if (slides) sizeStage(); redrawIn(document.body); });
  route();
})();
