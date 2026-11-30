/* Course site: plan-driven chapters and sections, router, notes/slides, classroom tools,
   presenter view, search, glossary, references, simulation index, progress, print/save,
   pen dock, feedback wiring. The course plan itself lives in js/course-plan.js. */
(function () {
  'use strict';

  /* ===== course plan ===== */
  const PLAN = window.COURSE_PLAN;
  const COURSE = Object.assign({}, PLAN.course, { startDate: new Date(PLAN.course.start + 'T00:00:00') });
  const CHAPTERS = PLAN.chapters;
  const pad = n => String(n).padStart(2, '0');
  const VER = () => '?v=' + (window.SITE_VERSION || '');
  CHAPTERS.forEach(c => {
    if (c.w) c.week = c.w[0] === c.w[1] ? 'W' + c.w[0] : 'W' + c.w[0] + '–' + c.w[1];
    (c.sections || []).forEach((s, i) => {
      s.ch = c; s.m = i + 1; s.pid = c.n + '.' + (i + 1);
      s.file = `lectures/ch${pad(c.n)}/${pad(i + 1)}-${s.slug}.html`;
      s.ready = (PLAN.ready || []).includes(s.pid);
    });
    c.readySecs = (c.sections || []).filter(s => s.ready);
  });
  const chByN = n => CHAPTERS.find(c => c.n === n);
  const READY = CHAPTERS.flatMap(c => c.readySecs);
  const secHash = (s, asSlides) => `#lecture-${s.ch.n}-${s.m}${asSlides ? '-slides' : ''}`;
  // Week number today (1 = week of the start date). Spring break is not accounted for.
  const weekNow = Math.floor((Date.now() - COURSE.startDate.getTime()) / (7 * 864e5)) + 1;
  const withNotes = CHAPTERS.filter(c => c.readySecs.length && c.w);
  const featured = withNotes.find(c => c.w[1] >= Math.max(weekNow, 1)) || withNotes[withNotes.length - 1] || CHAPTERS.find(c => c.readySecs.length);
  const weeksText = c => (!c.w ? 'Self-paced' : c.w[0] === c.w[1] ? 'Week ' + c.w[0] : 'Weeks ' + c.w[0] + '–' + c.w[1]);
  const isNowCh = c => c.w && weekNow >= c.w[0] && weekNow <= c.w[1];

  const G = window.GD, $ = id => document.getElementById(id), root = document.documentElement;
  const motion = () => !G.reducedMotion();
  const esc = s => String(s == null ? '' : s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  /* ===== progress (this browser) ===== */
  const PKEY = 'course-progress-v2';
  let prog = {};
  try { prog = JSON.parse(localStorage.getItem(PKEY) || '{}') || {}; } catch (e) { prog = {}; }
  window.Progress = {
    mark(kind, id) { prog[kind] = prog[kind] || {}; if (prog[kind][id]) return; prog[kind][id] = Date.now(); try { localStorage.setItem(PKEY, JSON.stringify(prog)); } catch (e) { /* ignore */ } renderHome(); },
    has(kind, id) { return !!(prog[kind] && prog[kind][id]); },
    count(kind) { return Object.keys(prog[kind] || {}).length; }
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

  /* ===== files ===== */
  const cache = {};
  const fetchText = path => (cache[path] = cache[path] || fetch(path + VER()).then(r => { if (!r.ok) throw new Error(r.status); return r.text(); }));
  const fetchSection = s => fetchText(s.file);
  const coursePy = () => fetchText('py/course.py').catch(() => '# course.py could not be loaded\n');
  function parseMeta(html) {
    const m = html.match(/<script type="application\/json" class="lecture-meta">([\s\S]*?)<\/script>/);
    try { return m ? JSON.parse(m[1]) : {}; } catch (e) { console.warn('lecture-meta is not valid JSON'); return {}; }
  }
  const loaded = {};
  const loadScript = src => (loaded[src] = loaded[src] || new Promise(res => {
    const s = document.createElement('script');
    s.src = src + VER(); s.onload = res; s.onerror = () => { console.warn('Could not load ' + src); res(); };
    document.head.appendChild(s);
  }));

  /* ===== state ===== */
  let view = 'home', slides = false, sec = null, lecN = null, units = [], cur = 0, meta = {};
  const instances = new Map();   // element -> widget instance
  const ctx = { instanceOf: el => (el ? instances.get(el) : null) };
  function initWidgets(scope) {
    scope.querySelectorAll('[data-widget]').forEach(el => {
      if (instances.has(el)) return;
      const f = window.Widgets && window.Widgets[el.dataset.widget];
      if (!f) { el.innerHTML = '<div class="soon-note">This simulation could not load.</div>'; el.dataset.widgetError = 'missing'; return; }
      try { instances.set(el, f(el, ctx) || { redraw() {} }); } catch (e) { console.error(e); el.innerHTML = '<div class="soon-note">This simulation failed to start.</div>'; el.dataset.widgetError = 'crashed'; }
    });
  }
  function destroyWidgets(scope) {
    [...instances.keys()].forEach(el => { if (!scope || scope.contains(el)) { const i = instances.get(el); try { i.destroy && i.destroy(); } catch (e) { /* ignore */ } instances.delete(el); } });
  }
  const redrawIn = scope => instances.forEach((inst, el) => { if (scope.contains(el)) { try { inst.redraw(); } catch (e) { /* ignore */ } } });

  /* ===== router ===== */
  const VIEWS = ['home', 'lecture', 'lab', 'glossary', 'references', 'license', 'guide', 'presenter', 'vote', 'feedback'];
  async function route() {
    const h = location.hash || '#home';
    let m;
    closeMenus();
    if ((m = h.match(/^#lecture-(\d+)(?:-(\d+))?(-slides)?$/))) { await showSection(+m[1], m[2] ? +m[2] : 0, !!m[3]); return; }
    if ((m = h.match(/^#presenter-(\d+)-(\d+)$/))) { setView('presenter'); startPresenter(+m[1], +m[2]); return; }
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
    if (v === 'lab') renderLab();
    if (v === 'license') renderCredits();
    if (v === 'glossary') renderGlossary();
    if (v === 'references') renderReferences();
    if (v === 'feedback') Feedback.renderPage($('v-feedback'), feedbackChapters());
    if (v !== 'lecture') window.scrollTo(0, 0);
  }
  const feedbackChapters = () => CHAPTERS.filter(c => c.n).map(c => ({ n: c.n, title: c.title, file: c.readySecs.length > 0 }));
  window.addEventListener('hashchange', route);
  const navCh = document.querySelector('[data-nav="lecture"]');
  if (navCh && featured) navCh.href = '#lecture-' + featured.n;

  /* ===== section view ===== */
  // The unit being read in the notes: the last one whose top is above 30% of the window height.
  function unitInView() {
    const line = innerHeight * 0.3; let k = 0;
    units.forEach((u, i) => { if (u.offsetParent && u.getBoundingClientRect().top <= line) k = i; });
    return k;
  }
  async function showSection(n, m, asSlides) {
    const c = chByN(n);
    const s = c && c.sections ? (m ? c.sections[m - 1] : (c.readySecs[0] || c.sections[0])) : null;
    // switching between notes and slides of the same section keeps your place (instructor, Nov 2026)
    const samePid = s && lecN === s.pid && view === 'lecture' && units.length;
    const switchTo = samePid && slides !== asSlides ? (asSlides ? 'slides' : 'notes') : null;
    const fromUnit = switchTo === 'slides' ? unitInView() : (switchTo === 'notes' ? cur : null);
    setView('lecture');
    slides = asSlides; root.classList.toggle('slides', slides);
    const base = s ? secHash(s) : '#lecture-' + n;
    $('mNotes').href = base; $('mSlides').href = base + '-slides';
    $('mNotes').toggleAttribute('aria-current', !slides); $('mSlides').toggleAttribute('aria-current', slides);
    document.querySelectorAll('.seg [aria-current]').forEach(a => a.setAttribute('aria-current', 'page'));
    // breadcrumb: the full path, every part a link (instructor, Nov 2026)
    const chTxt = `Chapter ${n}${c ? ' · ' + c.title : ''}`, secTxt = s ? `${s.pid} ${s.title}` : '';
    $('crumb').innerHTML = `<a href="#home">Home</a> / <a href="#lecture-${n}${slides ? '-slides' : ''}">${esc(chTxt)}</a>${s ? ` / <a href="${secHash(s, slides)}" aria-current="page">${esc(secTxt)}</a>` : ''}`;
    $('crumb').title = ['Home', chTxt, secTxt].filter(Boolean).join(' / ');
    const pid = s ? s.pid : 'ch' + n;
    if (lecN !== pid) {
      lecN = pid; sec = s;
      destroyWidgets($('chap')); $('chap').innerHTML = ''; units = []; meta = {};
      renderSideNav();
      const soon = msg => { $('chap').innerHTML = `<section class="unit" data-id="soon-${esc(pid)}" data-title="Coming soon"><h2>${s ? esc(s.pid + ' ' + s.title) : 'Chapter ' + n + (c ? ': ' + esc(c.title) : '')}</h2><p>${msg}</p></section>`; };
      if (!s || !s.ready) soon('These notes are not published yet.');
      else {
        $('chap').innerHTML = '<div class="soon-note">Loading…</div>';
        try {
          const [html] = await Promise.all([fetchSection(s), ...(c.scripts || []).map(loadScript)]);
          if (lecN !== pid) return;
          meta = parseMeta(html);
          $('chap').innerHTML = html;
        } catch (e) { soon('This section could not be loaded.'); }
      }
      setupSection(c, s);
      let saved = null;
      try { saved = sessionStorage.getItem('slide-' + pid); } catch (e) { /* ignore */ }
      cur = saved === 'last' ? units.length - 1 : (+(saved || 0) || 0);   // 'last': arrived here with Previous from the next section
      if (cur >= units.length || cur < 0) cur = 0;
      if (!slides) {
        let jump = null;
        try { jump = sessionStorage.getItem('jump'); sessionStorage.removeItem('jump'); } catch (e) { /* ignore */ }
        const target = jump && units.find(u => u.dataset.id === jump);
        if (target) setTimeout(() => target.scrollIntoView(), 120); else window.scrollTo(0, 0);
      }
    } else renderSideNav();
    if (switchTo === 'slides') cur = Math.max(0, Math.min(units.length - 1, fromUnit));
    if (slides) { sizeStage(); show(cur, switchTo === 'slides' ? 'all' : 'keep'); }
    else { units.forEach(u => { u.classList.remove('cur'); u.style.fontSize = ''; }); }
    if (switchTo === 'notes' && units[fromUnit]) {
      const u = units[fromUnit];
      requestAnimationFrame(() => window.scrollTo({ top: u.getBoundingClientRect().top + scrollY - 120, behavior: 'auto' }));
    }
    requestAnimationFrame(() => { redrawIn($('chap')); Ink.redrawAll(); });
    syncDock();
  }

  // Outline: chapter > section (the unit with an <h2>) > subsection (<h3 class="sub">). Numbers are automatic.
  // Headings are numbered here. All units marked .py (everything after the take-aways) form ONE
  // subsection, "Python (self-study)": they share its number and appear once in the contents.
  function numberHeadings(s) {
    let sub = 0, pyNo = null;
    units.forEach(u => {
      const h2 = u.querySelector(':scope > h2'), h3 = u.querySelector(':scope > h3.sub');
      const h = h2 || h3; if (!h) return;
      let span = h.querySelector('.no');
      if (!span) { span = document.createElement('span'); span.className = 'no'; h.prepend(span); }
      if (h3 && u.classList.contains('py')) {
        const first = !pyNo; if (first) pyNo = s.pid + '.' + (++sub);
        u.dataset.no = pyNo; u.dataset.level = first ? '2' : '3'; u.dataset.toc = 'Python (self-study)';
        span.textContent = ''; span.hidden = true;
        if (!u.querySelector(':scope > .pyhead')) h.insertAdjacentHTML('beforebegin', `<div class="pyhead"><span class="no">${esc(pyNo)}</span>Python (self-study)</div>`);
        return;
      }
      const no = h2 ? s.pid : s.pid + '.' + (++sub);
      u.dataset.level = h2 ? '1' : '2';
      span.textContent = no; u.dataset.no = no;
    });
  }
  function refsHTML(refs) {
    return '<ol class="refs">' + refs.map(r => `<li>${esc(r.text)}${r.url && /^https:\/\//.test(r.url) ? ` <a href="${esc(r.url)}" target="_blank" rel="noopener">link</a>` : ''}</li>`).join('') + '</ol>';
  }
  // Whiteboard pages: blank slides added during class to draw on. Stored per section in this browser.
  const WBKEY = 'entc689-whiteboards';
  const wbAll = () => { try { return JSON.parse(localStorage.getItem(WBKEY) || '{}') || {}; } catch (e) { return {}; } };
  const wbList = () => (wbAll()[lecN] || []);
  function wbSave(list) { const a = wbAll(); if (list.length) a[lecN] = list; else delete a[lecN]; try { localStorage.setItem(WBKEY, JSON.stringify(a)); } catch (e) { /* storage unavailable */ } }
  function wbUnit(id) {
    const u = document.createElement('section');
    u.className = 'unit wb'; u.dataset.id = id; u.dataset.title = 'Whiteboard';
    return u;
  }
  function footNums() {
    // the section's short name and the page number, no section number (instructor, Nov 2026)
    const short = sec ? (sec.short || sec.title.split(':')[0]) : '';
    units.forEach((u, k) => { const f = u.querySelector(':scope > .slidefoot > span:last-child'); if (f) f.textContent = `${short ? short + ' · ' : ''}${k + 1} / ${units.length}`; });
  }
  function addWhiteboard() {
    if (!slides || !units.length) return;
    const after = units[cur], id = `wb-${lecN}-${Date.now().toString(36)}`;
    // a page added after a whiteboard goes after that whiteboard's anchor slide, in order
    let anchor = after; while (anchor && anchor.classList.contains('wb')) anchor = anchor.previousElementSibling;
    const u = wbUnit(id);
    u.insertAdjacentHTML('beforeend', `<div class="slidefoot"><span>${esc(COURSE.code)} · ${esc(COURSE.title || '')}</span><span>${esc(COURSE.instructor || '')} · ${esc(COURSE.school || '')}</span><span></span></div>`);
    after.after(u);
    units = [...$('chap').querySelectorAll('.unit')];
    const list = wbList(), at = list.findIndex(w => w.id === after.dataset.id);
    const rec = { id, after: anchor ? anchor.dataset.id : units[0].dataset.id };
    const first = list.findIndex(w => w.after === rec.after);
    if (at >= 0) list.splice(at + 1, 0, rec); else if (first >= 0) list.splice(first, 0, rec); else list.push(rec);
    wbSave(list);
    footNums(); Ink.attach([u]);
    show(cur + 1, 0);
    if (!Ink.tool) $('tPen').click();
  }
  function removeWhiteboard() {
    const u = units[cur];
    if (!u || !u.classList.contains('wb')) return;
    Ink.clear([u]);
    wbSave(wbList().filter(w => w.id !== u.dataset.id));
    u.remove();
    units = [...$('chap').querySelectorAll('.unit')];
    footNums(); show(cur - 1, 'all');
  }

  function setupSection(c, s) {
    const chap = $('chap');
    units = [...chap.querySelectorAll('.unit')];
    if (s && s.ready && units.length) {
      // every section opens with a section-head unit; create one from the plan if the file has none
      if (!units.some(u => u.querySelector(':scope > h2'))) {
        const head = document.createElement('section');
        head.className = 'unit section-head'; head.dataset.id = `c${pad(c.n)}-s${pad(s.m)}-head`; head.dataset.title = s.title;
        head.innerHTML = `<h2>${esc(s.title)}</h2>`;
        chap.prepend(head);
      }
      const headUnit = [...chap.querySelectorAll('.unit')].find(u => u.querySelector(':scope > h2'));
      headUnit.classList.add('section-head');
      if (!headUnit.querySelector('.kick')) headUnit.insertAdjacentHTML('afterbegin', `<div class="kick">Chapter ${c.n} · ${esc(c.title)} · ${esc(weeksText(c))}</div>`);
      if (meta.references && meta.references.length) {
        const r = document.createElement('section');
        r.className = 'unit refs-unit'; r.dataset.id = `c${pad(c.n)}-s${pad(s.m)}-refs`; r.dataset.title = 'References';
        r.innerHTML = '<h3 class="sub">References and further reading</h3>' + refsHTML(meta.references);
        chap.appendChild(r);
      }
      const i = c.sections.indexOf(s), pv = c.sections[i - 1], nx = c.sections[i + 1];
      const link = (x, dir) => x ? `<a class="btn ${x.ready ? '' : 'off'}" ${x.ready ? `href="${secHash(x)}"` : ''}>${dir < 0 ? '← ' : ''}${esc(x.pid + ' ' + x.title)}${dir > 0 ? ' →' : ''}</a>` : '<span></span>';
      chap.insertAdjacentHTML('beforeend', `<div class="nextprev notes-only">${link(pv, -1)}${link(nx, 1)}</div>`);
      // worked examples: number them (Example 3.2.1, 3.2.2 ...) and put the solution behind a button
      chap.querySelectorAll('.example').forEach((ex, k) => {
        if (ex.querySelector(':scope > .ex-h')) return;
        const no = `${s.pid}.${k + 1}`; ex.dataset.no = no;
        ex.insertAdjacentHTML('afterbegin', `<div class="ex-h"><span class="ex-tag">Example ${esc(no)}</span><span class="ex-tt">${esc(ex.dataset.title || '')}</span></div>`);
        const sol = ex.querySelector(':scope > .ex-sol');
        if (!sol) return;
        sol.insertAdjacentHTML('afterbegin', '<div class="ex-lbl">Solution</div>');
        const b = document.createElement('button'); b.type = 'button'; b.className = 'ex-tog'; b.textContent = 'Show solution'; b.setAttribute('aria-expanded', 'false');
        sol.before(b); ex.classList.add('closed');
        if (!ex.closest('.notes-only')) sol.classList.add('f');
        b.onclick = () => { const open = ex.classList.toggle('closed') === false; b.textContent = open ? 'Hide solution' : 'Show solution'; b.setAttribute('aria-expanded', String(open)); if (open) redrawIn(sol); };
      });
      // blank whiteboard pages the presenter added to this section's slides earlier (they keep their ink)
      wbList().forEach(w => { let a = chap.querySelector(`.unit[data-id="${CSS.escape(w.after)}"]`); if (!a) return; while (a.nextElementSibling && a.nextElementSibling.classList.contains('wb')) a = a.nextElementSibling; a.after(wbUnit(w.id)); });
      units = [...chap.querySelectorAll('.unit')];
      // slide footer on every slide: course, instructor and school, section and page number
      units.forEach(u => {
        if (u.querySelector(':scope > .slidefoot')) return;
        u.insertAdjacentHTML('beforeend', `<div class="slidefoot"><span>${esc(COURSE.code)} · ${esc(COURSE.title || '')}</span><span>${esc(COURSE.instructor || '')} · ${esc(COURSE.school || '')}</span><span></span></div>`);
      });
      footNums();
      numberHeadings(s);
    }
    // code cells and exercises
    chap.querySelectorAll('.cell[data-cell]').forEach(el => {
      if (el.hasAttribute('data-static')) { PyCell.mountStatic(el); return; }
      const plot = el.dataset.plot === 'gd';
      let path = null, note = 'Run the code to draw its path here.';
      const drawRun = () => {
        const cv = el.querySelector('.runmap'); if (!cv || !cv.offsetParent) return;
        const col = { low: G.css('--c-low'), high: G.css('--c-high'), line: G.css('--c-line') };
        const A = G.fit(cv, 1.45), m = G.mapper(G.VIEW, A.w, A.h);
        G.contour(A.ctx, A.w, A.h, A.dpr, col); G.drawStar(A.ctx, m, G.css('--ink'));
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
    chap.querySelectorAll('.course-py').forEach(p => coursePy().then(t => (p.textContent = t)));
    initWidgets(chap);
    const mj = window.MathJax;
    if (mj && mj.startup && mj.startup.promise) mj.startup.promise.then(() => mj.typesetPromise([chap])).then(() => { chap.dataset.typeset = lecN; Ink.redrawAll(); redrawIn(chap); }).catch(() => {});
    Ink.attach(units);
    Feedback.attach(units.filter(u => !u.classList.contains('wb')), c ? { n: c.n, title: c.title } : { n: 0, title: '' });
    const last = units[units.length - 1];
    if (last && s && s.ready) {
      const io = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting && !slides) { Progress.mark('read', s.pid); io.disconnect(); } }), { threshold: 0.3 });
      io.observe(last);
    }
    renderSideNav();
    renderOnPage();
  }

  // "On this page": the subsections of the open section, in a column on the right (or a menu above the
  // section on narrower screens). The subsection being read is highlighted while you scroll.
  let otpIO = null;
  function renderOnPage() {
    if (otpIO) { otpIO.disconnect(); otpIO = null; }
    const subs = units.filter(u => u.dataset.level === '2');
    const rail = $('otp'), menu = $('otpM');
    if (!sec || !subs.length) { rail.hidden = true; menu.hidden = true; return; }
    const list = subs.map(u => `<a href="#" data-u="${esc(u.dataset.id)}"><span class="tn">${esc(u.dataset.no)}</span><span>${esc(u.dataset.toc || u.dataset.title)}</span></a>`).join('');
    rail.innerHTML = `<div class="otp-h">On this page</div><div class="otp-l">${list}</div><a href="#" class="otp-top">Back to top</a>`;
    menu.innerHTML = `<summary><span class="otp-h">On this page</span><span class="otp-cur"></span></summary><div class="otp-l">${list}</div>`;
    rail.hidden = false; menu.hidden = false; menu.open = false;
    const links = [...rail.querySelectorAll('.otp-l a'), ...menu.querySelectorAll('.otp-l a')];
    links.forEach(a => a.addEventListener('click', e => {
      e.preventDefault(); menu.open = false;
      const u = units.find(x => x.dataset.id === a.dataset.u);
      if (u) u.scrollIntoView({ behavior: motion() ? 'smooth' : 'auto' });
    }));
    rail.querySelector('.otp-top').addEventListener('click', e => { e.preventDefault(); scrollTo({ top: 0, behavior: motion() ? 'smooth' : 'auto' }); });
    const mark = id => {
      const k = subs.findIndex(u => u.dataset.id === id);
      links.forEach(a => { const j = subs.findIndex(u => u.dataset.id === a.dataset.u); a.classList.toggle('on', j === k); a.classList.toggle('done', k >= 0 && j < k); });
      const u = subs[k]; menu.querySelector('.otp-cur').textContent = u ? u.dataset.no + ' ' + u.dataset.title : '';
      const on = rail.querySelector('.otp-l a.on'); if (on && rail.scrollHeight > rail.clientHeight) { const r = on.getBoundingClientRect(), b = rail.getBoundingClientRect(); if (r.top < b.top + 40 || r.bottom > b.bottom - 40) rail.scrollTop += r.top - b.top - b.height / 3; }
    };
    otpIO = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting && !slides) mark(e.target.dataset.level === '2' ? e.target.dataset.id : e.target.classList.contains('py') ? (units.find(x => x.classList.contains('py') && x.dataset.level === '2') || {}).dataset?.id : null); }), { rootMargin: '-15% 0px -75% 0px' });
    units.forEach(u => otpIO.observe(u));
  }

  // Sidebar: two levels (chapter, section). Clicking the open chapter collapses it; clicking again expands it.
  const navState = { ch: null, chOpen: true };
  function renderSideNav() {
    const cn = sec ? sec.ch.n : (lecN && +String(lecN).replace('ch', '')) || 0;
    if (navState.ch !== cn) { navState.ch = cn; navState.chOpen = true; }
    const PARTC = ['--p-teal', '--p-blue', '--p-purple', '--p-orange', '--p-gold'];
    $('sideNav').innerHTML = PLAN.parts.map((p, pi) => `<div class="ncard" style="--pc:var(${PARTC[pi % PARTC.length]})"><div class="nh">${esc(p.title)}</div>` + p.chapters.map(k => {
      const c = chByN(k); if (!c) return '';
      const isCur = k === cn;
      const chOpen = isCur && navState.chOpen;
      let h = `<a href="#lecture-${k}" class="${isCur ? 'cur' : ''} ${c.readySecs.length ? '' : 'lock'} ${c.sections ? 'tog' : ''} ${chOpen ? 'open' : ''}" ${c.sections ? `aria-expanded="${chOpen}"` : ''} data-ch="${k}"><span>${k}</span>${esc(c.title)}</a>`;
      if (chOpen && c.sections) {
        h += '<div class="secs">' + c.sections.map(s => {
          const on = sec && s.pid === sec.pid;
          let a = `<a class="sec ${on ? 'on' : ''} ${s.ready ? '' : 'lock'}" ${on ? 'data-cursec="1"' : ''} ${s.ready ? `href="${secHash(s, slides)}"` : ''} ${on ? 'aria-current="page"' : ''}><span class="tn">${s.pid}</span><span class="tl">${esc(s.title)}${Progress.has('read', s.pid) ? ' <i class="tick" title="Read">✓</i>' : ''}</span></a>`;
          return a;
        }).join('') + '</div>';
      }
      return h;
    }).join('') + '</div>').join('');
    $('sideNav').querySelectorAll('a[data-ch]').forEach(a => a.addEventListener('click', e => {
      if (+a.dataset.ch !== cn || !a.classList.contains('tog')) return;     // another chapter: navigate as usual
      e.preventDefault(); navState.chOpen = !navState.chOpen; renderSideNav();
    }));
    const cs = $('sideNav').querySelector('a[data-cursec]');
    if (cs) cs.addEventListener('click', e => { e.preventDefault(); if (slides) show(0, 'all'); else scrollTo({ top: 0, behavior: motion() ? 'smooth' : 'auto' }); });
  }

  /* ===== slides ===== */
  let spkOn = false;
  function sizeStage() {
    // the slide fills the window (a small margin) or, in full screen, the whole screen edge to edge
    const m = root.classList.contains('fs') ? 0 : 16;
    root.style.setProperty('--sw', Math.max(280, Math.min(innerWidth - m, (innerHeight - m) * 16 / 9)) + 'px');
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
    $('pNum').innerHTML = `<b>${cur + 1}</b><span class="sl"> / </span><i>${units.length}</i>`; $('pNum').setAttribute('aria-label', `Slide ${cur + 1} of ${units.length}. Activate to type another slide number`); syncPill();
    $('sProg').style.setProperty('--p', ((cur + 1) / units.length * 100) + '%');
    if ($('oDrawer').classList.contains('open')) $('oList').querySelectorAll('.odi').forEach(b => b.classList.toggle('cur', +b.dataset.k === cur));
    $('spk').innerHTML = '<b>Speaker notes · </b>' + ((u.querySelector('.speaker') || {}).innerHTML || '—');
    try { sessionStorage.setItem('slide-' + lecN, String(cur)); } catch (e) { /* ignore */ }
    if (cur === units.length - 1 && sec && sec.ready) Progress.mark('read', sec.pid);
    onSlide(u); fitSlide(u); if (u.dataset.fit !== '100') onSlide(u);
    u.querySelectorAll('img').forEach(im => { if (!im.complete) im.addEventListener('load', () => { if (units[cur] === u) { fitSlide(u); onSlide(u); } }, { once: true }); });
    [160, 700].forEach(ms => setTimeout(() => { if (slides && units[cur] === u && (ms === 160 || over(u))) { const f = u.dataset.fit; fitSlide(u); if (u.dataset.fit !== f) onSlide(u); } }, ms));   // widgets that size themselves a moment later
    broadcast();
    requestAnimationFrame(() => Ink.redrawAll());
  }
  // Autofit, like PowerPoint: shrink a slide's text (down to 64%) when its content is taller than the slide.
  // On a slide with room to spare, card grids, reference lists, tables, chats and prompt boxes grow (up to 160%,
  // through --gb) and a card grid that ends the slide stretches down to the footer. Titles and paragraphs keep their size.
  const over = u => u.scrollHeight > u.clientHeight + 4;
  const GROW = ':scope > .ccards, :scope ol.refs, :scope > .tw, :scope .chat, :scope .prompt-anat';
  function fitSlide(u) {
    if (!u) return;
    u.style.fontSize = ''; u.style.removeProperty('--gb'); u.style.removeProperty('--fk');
    u.querySelectorAll(':scope > .ccards[style]').forEach(c => (c.style.minHeight = ''));
    if (!slides || u.querySelector('.exercise')) return;
    let pct = 100;
    while (over(u) && pct > 64) { pct -= 4; u.style.fontSize = pct + '%'; u.style.setProperty('--fk', 100 / pct); }
    u.dataset.fit = String(pct);
    if (pct !== 100 || u.classList.contains('section-head')) return;
    if (![...u.querySelectorAll(GROW)].some(e => e.offsetParent)) return;
    if ([...u.querySelectorAll('.bench, .cell, canvas:not(.ink-layer)')].some(e => e.offsetParent)) return;
    let g = 1;
    while (g < 1.6) {
      const ng = Math.round((g + 0.05) * 100) / 100;
      u.style.setProperty('--gb', ng);
      if (over(u)) { if (g === 1) u.style.removeProperty('--gb'); else u.style.setProperty('--gb', g); break; }
      g = ng;
    }
    u.dataset.grow = String(g);
    // a grid of cards that ends the slide stretches down to the footer
    const flow = [...u.children].filter(c => !c.matches('.slidefoot, .ink-layer') && getComputedStyle(c).display !== 'none' && getComputedStyle(c).position !== 'absolute');
    const last = flow[flow.length - 1];
    if (last && last.classList.contains('ccards')) {
      const room = u.getBoundingClientRect().bottom - (parseFloat(getComputedStyle(u).paddingBottom) || 0) - last.getBoundingClientRect().bottom - (parseFloat(getComputedStyle(last).marginBottom) || 0);
      if (room > 8) { last.style.minHeight = (last.getBoundingClientRect().height + room) + 'px'; if (over(u)) last.style.minHeight = ''; }
    }
  }
  function onSlide(u) { unitInsts(u).forEach(i => { try { (i.onSlide || i.redraw).call(i, u); } catch (e) { /* ignore */ } }); }
  function next() {
    if (!slides) return;
    const hid = frags(units[cur]).filter(f => !f.classList.contains('shown'));
    if (hid.length) { hid[0].classList.add('shown'); onSlide(units[cur]); broadcast(); }
    else if (cur < units.length - 1) show(cur + 1, 0);
    else goSection(1);
  }
  function prev() {
    if (!slides) return;
    const shown = frags(units[cur]).filter(f => f.classList.contains('shown'));
    if (shown.length > (autoFirst(units[cur]) ? 1 : 0)) { shown[shown.length - 1].classList.remove('shown'); onSlide(units[cur]); broadcast(); }
    else if (cur > 0) show(cur - 1, 'all');
    else goSection(-1);
  }
  // The slides run on through the whole course: past the last slide of a section comes the first slide of the
  // next ready section, and before the first slide the last slide of the previous one.
  const nextSec = d => { const i = sec ? READY.findIndex(s => s.pid === sec.pid) : -1; return i < 0 ? null : READY[i + d] || null; };
  function goSection(d) {
    const t = nextSec(d);
    if (!t) return;
    try { sessionStorage.setItem('slide-' + t.pid, d > 0 ? '0' : 'last'); } catch (e) { /* ignore */ }
    location.hash = secHash(t, true);
  }
  $('sNext').onclick = next; $('sPrev').onclick = prev;
  $('sNotes').onclick = () => { spkOn = !spkOn; $('sNotes').setAttribute('aria-pressed', String(spkOn)); $('spk').hidden = !spkOn; };
  // All slides: live thumbnails (each slide cloned and scaled down), filterable by number or words
  const slideKey = (u, k) => ((u.dataset.no || '') + ' ' + (u.dataset.title || '') + ' #' + (k + 1)).toLowerCase();
  const matches = (key, q) => q.toLowerCase().split(/\s+/).filter(Boolean).every(w => key.includes(w) || ('#' + w) === key.split(' ').pop());
  function overview(force) {
    const o = $('over');
    const open = force != null ? force : o.hidden;
    if (!open) { o.hidden = true; return; }
    openOutline(false);
    const sw = parseFloat(getComputedStyle(root).getPropertyValue('--sw')) || 1000;
    const og = $('og'); og.innerHTML = '';
    o.hidden = false; $('ovSearch').value = '';
    units.forEach((u, k) => {
      const b = document.createElement('button'); b.className = 'ot' + (k === cur ? ' cur' : ''); b.dataset.k = k; b.dataset.s = slideKey(u, k);
      const fr = document.createElement('div'); fr.className = 'ot-fr';
      const inner = document.createElement('div'); inner.className = 'chap ot-in'; inner.inert = true; inner.style.width = sw + 'px';
      const c = u.cloneNode(true); c.classList.add('cur'); c.style.fontSize = u.style.fontSize;
      c.querySelectorAll('.speaker, .ink-layer').forEach(e => e.remove());
      c.querySelectorAll('[id]').forEach(e => { if (!e.closest('svg')) e.removeAttribute('id'); });
      c.querySelectorAll('.f').forEach(f => f.classList.add('shown'));
      const oc = [...u.querySelectorAll('canvas:not(.ink-layer)')], cc = [...c.querySelectorAll('canvas')];
      cc.forEach((cv, n) => { const src = oc[n]; if (!src || !src.width) return; try { cv.width = src.width; cv.height = src.height; cv.getContext('2d').drawImage(src, 0, 0); } catch (e) { /* ignore */ } });
      inner.appendChild(c); fr.appendChild(inner); b.appendChild(fr);
      b.insertAdjacentHTML('beforeend', `<span class="ot-l"><b>${k + 1}</b>${esc((u.dataset.no ? u.dataset.no + ' ' : '') + (u.dataset.title || ''))}</span>`);
      b.onclick = () => { o.hidden = true; show(k, 'all'); };
      og.appendChild(b);
    });
    requestAnimationFrame(() => {
      const f = og.querySelector('.ot-fr'); if (!f) return;
      const sc = f.clientWidth / sw; og.querySelectorAll('.ot-in').forEach(n => (n.style.transform = `scale(${sc})`));
      const c = og.querySelector('.ot.cur'); if (c) c.scrollIntoView({ block: 'center' }); if (c) c.focus({ preventScroll: true });
    });
  }
  $('ovSearch').addEventListener('input', () => { const q = $('ovSearch').value; $('og').querySelectorAll('.ot').forEach(b => (b.hidden = !matches(b.dataset.s, q))); });
  $('ovSearch').addEventListener('keydown', e => {
    if (e.key === 'Escape') { e.preventDefault(); overview(false); }
    if (e.key === 'Enter') { const b = [...$('og').querySelectorAll('.ot')].find(x => !x.hidden); if (b) b.click(); }
  });
  $('ovClose').onclick = () => overview(false);
  // Contents drawer: the whole course (parts, chapters, sections), with the slides of the open section listed
  // under it. A section opens its slides; a slide jumps there. Search covers sections and this section's slides.
  const OD_PARTC = ['--p-teal', '--p-blue', '--p-purple', '--p-orange', '--p-gold'];
  function openOutline(force) {
    const d = $('oDrawer');
    const open = force != null ? force : !d.classList.contains('open');
    d.classList.toggle('open', open);
    if (!open) return;
    const curCh = sec ? sec.ch.n : null;
    const slideRows = () => units.map((u, k) => `<button class="odi${k === cur ? ' cur' : ''}${u.dataset.level === '1' ? ' l1' : ''}" data-k="${k}" data-s="${esc(slideKey(u, k))}"><span class="on">${esc(u.dataset.no || '')}</span><span>${esc(u.dataset.title || '')}</span><span class="opn">${k + 1}</span></button>`).join('');
    $('oList').innerHTML = PLAN.parts.map((p, pi) => `<div class="odp" style="--pc:var(${OD_PARTC[pi % OD_PARTC.length]})">${esc(p.title)}</div>` + p.chapters.map(n => {
      const c = chByN(n); if (!c) return '';
      const secs = (c.sections || []).map(s => {
        const isCur = sec && s.pid === sec.pid, key = esc((s.pid + ' ' + s.title).toLowerCase());
        const row = s.ready
          ? `<a class="odsec${isCur ? ' cur' : ''}" href="${secHash(s, true)}" data-s="${key}"><span class="on">${esc(s.pid)}</span><span>${esc(s.title)}</span></a>`
          : `<span class="odsec off" data-s="${key}"><span class="on">${esc(s.pid)}</span><span>${esc(s.title)}</span><span class="opn">soon</span></span>`;
        return row + (isCur ? `<div class="odslides">${slideRows()}</div>` : '');
      }).join('');
      return `<details class="odc" data-s="${esc((n + ' ' + c.title).toLowerCase())}"${n === curCh ? ' open' : ''}><summary><span class="on">${n}</span><span>${esc(c.title)}</span></summary>${secs || '<span class="odsec off"><span class="on"></span><span>Sections coming soon</span></span>'}</details>`;
    }).join('')).join('');
    $('oList').querySelectorAll('.odi').forEach(b => (b.onclick = () => { openOutline(false); show(+b.dataset.k, 'all'); }));
    $('oList').querySelectorAll('a.odsec').forEach(a => a.addEventListener('click', () => openOutline(false)));
    $('oSearch').value = ''; $('oNone').hidden = true;
    const c = $('oList').querySelector('.odi.cur') || $('oList').querySelector('.odsec.cur'); if (c) c.scrollIntoView({ block: 'center' });
  }
  $('oSearch').addEventListener('input', () => {
    const q = $('oSearch').value.trim(); let n = 0;
    $('oList').querySelectorAll('details.odc').forEach(dd => {
      const chHit = !!q && matches(dd.dataset.s, q);
      let any = false;
      dd.querySelectorAll('.odi, .odsec').forEach(b => { const ok = !q || chHit || (b.dataset.s && matches(b.dataset.s, q)); b.hidden = !ok; if (ok) { any = true; n++; } });
      dd.hidden = !!q && !any;
      if (q && any) dd.open = true;
    });
    $('oList').querySelectorAll('.odp').forEach(p => { let el = p.nextElementSibling, vis = false; while (el && !el.classList.contains('odp')) { if (!el.hidden) vis = true; el = el.nextElementSibling; } p.hidden = !vis; });
    $('oNone').hidden = n > 0;
  });
  $('oSearch').addEventListener('keydown', e => {
    if (e.key === 'Escape') { e.preventDefault(); openOutline(false); }
    if (e.key === 'Enter') { const b = [...$('oList').querySelectorAll('.odi, a.odsec')].find(x => !x.hidden && !x.closest('[hidden]')); if (b) b.click(); }
  });
  $('oTab').onclick = () => openOutline(true);
  // a click anywhere outside the open drawer (on the slide, the toolbar, the arrows) closes it
  document.addEventListener('pointerdown', e => {
    const d = $('oDrawer');
    if (d.classList.contains('open') && !d.contains(e.target) && !e.target.closest('#oTab')) openOutline(false);
  }, true);
  $('oClose').onclick = () => openOutline(false);
  $('aPrev').onclick = () => prev(); $('aNext').onclick = () => next();
  // Show the edge arrows while the mouse moves; in fullscreen the toolbar slides down when the mouse reaches the top
  let liveT = null;
  document.addEventListener('mousemove', e => {
    if (!slides) return;
    root.classList.add('mouse-live'); clearTimeout(liveT); liveT = setTimeout(() => root.classList.remove('mouse-live'), 2200);
    if (slides) { const bar = document.querySelector('.lecbar'); if (e.clientY < 30) bar.classList.add('peek'); else if (e.clientY > bar.offsetHeight + 30) bar.classList.remove('peek'); }
  });
  document.addEventListener('fullscreenchange', () => setFs(!!document.fullscreenElement));
  $('sOver').onclick = () => overview();
  // Full screen: the browser's real full screen when it allows it; otherwise (embedded viewers, some app panes)
  // the same edge-to-edge presentation inside the window. Esc or F leaves it.
  const setFs = on => { root.classList.toggle('fs', on); document.querySelector('.lecbar').classList.remove('peek'); if (slides) { sizeStage(); fitSlide(units[cur]); onSlide(units[cur]); } syncPill(); };
  $('sFull').onclick = () => {
    if (document.fullscreenElement) { document.exitFullscreen().catch(() => {}); return; }
    if (root.classList.contains('fs')) { setFs(false); return; }
    setFs(true);
    const p = root.requestFullscreen ? root.requestFullscreen() : null;
    if (p && p.catch) p.catch(() => { /* not allowed here: keep the in-window version */ });
  };
  let tx = null;
  $('chap').addEventListener('touchstart', e => { tx = (!slides || Ink.tool || e.target.closest('input, button, canvas, textarea, select, .ed, .console, a')) ? null : e.touches[0].clientX; }, { passive: true });
  $('chap').addEventListener('touchend', e => { if (tx == null) return; const dx = e.changedTouches[0].clientX - tx; if (Math.abs(dx) > 60) (dx < 0 ? next : prev)(); tx = null; });

  /* ===== presenter view (second window, same computer) ===== */
  let chan = null;
  try { chan = new BroadcastChannel('course-present'); } catch (e) { chan = null; }
  function broadcast() {
    if (!chan || !slides || !units.length) return;
    const u = units[cur], fs = frags(u);
    chan.postMessage({ type: 'state', lec: lecN, cur, total: units.length, shown: fs.filter(f => f.classList.contains('shown')).length, frags: fs.length, titles: units.map(x => x.dataset.title || ''), notes: (u.querySelector('.speaker') || {}).innerHTML || '' });
  }
  if (chan) chan.onmessage = e => {
    const d = e.data || {};
    if (d.type === 'cmd' && view === 'lecture' && slides && d.lec === lecN) { if (d.cmd === 'next') next(); else if (d.cmd === 'prev') prev(); else if (d.cmd === 'hello') broadcast(); }
    if (d.type === 'state' && view === 'presenter') presenterState(d);
  };
  $('sPresenter').onclick = () => {
    if (!sec) return;
    const hash = `#presenter-${sec.ch.n}-${sec.m}`;
    const w = window.open(location.href.split('#')[0] + hash, 'course-presenter', 'width=1100,height=700');
    if (!w) { $('sPresenter').textContent = 'Allow pop-ups, or open ' + hash; }
  };
  let pT0 = Date.now(), pPaused = 0, pRun = true, pTimer = 0, pLec = null;
  function startPresenter(n, m) {
    pLec = n + '.' + m;
    $('pLink').textContent = 'Keep the slides window open on the projector. This window controls it.';
    clearInterval(pTimer);
    pTimer = setInterval(() => {
      const s = Math.floor(((pRun ? Date.now() : pPaused) - pT0) / 1000);
      $('pClock').textContent = String(Math.floor(s / 60)).padStart(2, '0') + ':' + String(s % 60).padStart(2, '0');
      $('pTime').textContent = 'Clock ' + new Date().toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' });
    }, 500);
    if (chan) chan.postMessage({ type: 'cmd', cmd: 'hello', lec: pLec });
  }
  function presenterState(d) {
    if (d.lec !== pLec) return;
    const t = d.titles || [];
    $('pCur').textContent = (d.cur + 1) + ' · ' + (t[d.cur] || '');
    $('pFr').textContent = d.frags ? `· step ${d.shown} of ${d.frags}` : '';
    $('pNotes2').innerHTML = d.notes || '<span style="color:var(--ink-2)">No speaker notes for this slide.</span>';
    $('pNext').textContent = d.shown < d.frags ? 'Next step on this slide' : (t[d.cur + 1] != null ? (d.cur + 2) + ' · ' + t[d.cur + 1] : 'End of section');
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
  // Set the page up for printing (synchronously, so it also works from the browser's own Print command)
  // and return a function that puts it back.
  function preparePrint(kind) {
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
    units.forEach(u => { u.style.fontSize = ''; u.style.removeProperty('--fk'); u.style.removeProperty('--gb'); });
    // pen layers with no ink are left out of the print (some PDF printers paint an empty canvas white over the slide)
    units.forEach(u => { const c = u.querySelector(':scope > .ink-layer'); if (c) c.classList.toggle('print-empty', !Ink.count([u])); });
    redrawIn($('chap')); Ink.redrawAll();
    // the ink itself prints as a transparent PNG picture of the canvas, so it never hides the slide under it
    const inkPics = [];
    units.forEach(u => {
      const c = u.querySelector(':scope > .ink-layer');
      if (!c || c.classList.contains('print-empty') || !c.width) return;
      const im = new Image(); im.className = 'ink-print'; im.alt = ''; im.src = c.toDataURL('image/png');
      im.style.cssText = `position:absolute;left:0;top:0;width:${c.style.width};height:${c.style.height};pointer-events:none;z-index:5`;
      c.after(im); c.classList.add('print-hide'); inkPics.push([c, im]);
    });
    return () => {
      inkPics.forEach(([c, im]) => { im.remove(); c.classList.remove('print-hide'); });
      root.classList.remove('printing', 'print-slides', 'print-no-ink', 'print-no-code', 'print-solutions');
      document.querySelectorAll('.reveal-target').forEach(t => { if (t.classList.contains('was-closed')) t.classList.remove('revealed'); t.classList.remove('was-open', 'was-closed'); });
      pageStyle.remove();
      slides = wasSlides; root.classList.toggle('slides', slides);
      if (slides) show(cur, 'keep'); else units.forEach(u => u.classList.remove('cur'));
      requestAnimationFrame(() => { redrawIn($('chap')); Ink.redrawAll(); });
    };
  }
  let printRestore = null;
  async function doPrint(kind) {
    closeMenus();
    printRestore = preparePrint(kind);
    await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
    redrawIn($('chap')); Ink.redrawAll();
    await new Promise(r => setTimeout(r, 120));
    try { window.print(); } catch (e) { /* blocked */ }
    setTimeout(() => { if (printRestore && root.classList.contains('printing')) { printRestore(); printRestore = null; } }, 1500);
  }
  // The browser's own Print (Cmd/Ctrl+P, File > Print): print what is on screen, the slides one per landscape page
  // or the notes as a handout, with the same settings as the Print / Save menu.
  window.addEventListener('beforeprint', () => { if (!printRestore && view === 'lecture' && units.length) printRestore = preparePrint(slides ? 'slides' : 'notes'); });
  window.addEventListener('afterprint', () => { if (printRestore) { const r = printRestore; printRestore = null; r(); } });
  $('pNotes').onclick = () => doPrint('notes');
  $('pSlides').onclick = () => doPrint('slides');

  // Build a Jupyter notebook from the section source.
  const fileStem = s => `ch${pad(s.ch.n)}-${pad(s.m)}-${s.slug}`;
  async function notebook() {
    const s = sec; if (!s || !s.ready) return;
    const d = new DOMParser().parseFromString(await fetchSection(s), 'text/html');
    const md = t => ({ cell_type: 'markdown', metadata: {}, source: t.split(/(?<=\n)/) });
    const code = t => ({ cell_type: 'code', metadata: {}, execution_count: null, outputs: [], source: t.replace(/\s+$/, '').split(/(?<=\n)/) });
    const tex = el => el.textContent.replace(/\\class\{[^}]*\}\{([^}]*)\}/g, '$1').replace(/\\\(|\\\)/g, '$').replace(/\s+\n/g, '\n').replace(/[ \t]+/g, ' ').trim();
    const cells = [md(`# ${s.pid} ${s.title}\n\n${COURSE.code} · Chapter ${s.ch.n}: ${s.ch.title}. Run the first cell once to create \`course.py\` (data and helpers used in the notes).`), code('%%writefile course.py\n' + await coursePy())];
    d.querySelectorAll('.unit').forEach(u => {
      const h = u.querySelector(':scope > h2, :scope > h3.sub');
      const parts = [];
      if (h && h.tagName === 'H3') parts.push('## ' + h.textContent.trim());
      u.querySelectorAll(':scope > p, :scope > .eq, :scope > ul, :scope > ol, :scope > .box, :scope > .goals').forEach(el => {
        if (el.matches('ul, ol')) parts.push([...el.querySelectorAll('li')].map(li => '- ' + tex(li)).join('\n'));
        else parts.push(tex(el));
      });
      if (parts.filter(Boolean).length) cells.push(md(parts.filter(Boolean).join('\n\n')));
      u.querySelectorAll('.cell script[type="text/x-python"]').forEach(x => cells.push(code(x.textContent.replace(/^\n/, ''))));
      u.querySelectorAll('.exercise').forEach(ex => {
        cells.push(md('### ' + (ex.dataset.title || 'Exercise') + '\n\n' + tex(ex.querySelector('.ex-q') || ex)));
        const st = ex.querySelector('script.starter'); if (st) cells.push(code(st.textContent.replace(/^\n/, '')));
      });
    });
    const nb = { cells, metadata: { kernelspec: { display_name: 'Python 3', language: 'python', name: 'python3' }, language_info: { name: 'python' } }, nbformat: 4, nbformat_minor: 5 };
    CourseSave(fileStem(s) + '.ipynb', JSON.stringify(nb, null, 1), 'application/x-ipynb+json');
  }
  function pyScript() {
    const s = sec; if (!s) return;
    const parts = [`# ${s.pid} ${s.title}\n# Code from the ${COURSE.code} notes, Chapter ${s.ch.n}: ${s.ch.title}.\n# Needs course.py in the same folder (download it from the Print / Save menu).\n`];
    units.forEach(u => {
      [...u.querySelectorAll('.cell[data-default]')].forEach(c => { const inst = instances.get(c); parts.push(`\n# %% ${u.dataset.title}\n` + (inst && inst.code ? inst.code.code : c.dataset.default)); });
    });
    CourseSave(fileStem(s) + '.py', parts.join('\n'), 'text/x-python');
  }
  $('dNb').onclick = () => { closeMenus(); notebook(); };
  $('dPy').onclick = () => { closeMenus(); pyScript(); };
  $('dCourse').onclick = async () => { closeMenus(); CourseSave('course.py', await coursePy(), 'text/x-python'); };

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

  /* ===== site-wide index of sections (search, glossary, references, simulations) ===== */
  let siteIndex = null;
  function buildIndex() {
    if (siteIndex) return siteIndex;
    siteIndex = (async () => {
      const out = { units: [], glossary: [], refs: [], sims: [] };
      await Promise.all(READY.map(async s => {
        try {
          const html = await fetchSection(s), m = parseMeta(html);
          const d = new DOMParser().parseFromString(html, 'text/html');
          d.querySelectorAll('.unit').forEach((u, k) => {
            u.querySelectorAll('[data-widget]').forEach(w => { if (!/^(predict|poll|logos)$/.test(w.dataset.widget)) out.sims.push({ sec: s, id: u.dataset.id, title: w.dataset.title || u.dataset.title || 'Simulation' }); });
            u.querySelectorAll('.speaker, script').forEach(x => x.remove());
            out.units.push({ sec: s, k, id: u.dataset.id, title: u.dataset.title || '', text: u.textContent.replace(/\\class\{[^}]*\}\{([^}]*)\}/g, '$1').replace(/\s+/g, ' ').trim() });
          });
          Object.entries(m.glossary || {}).forEach(([t, def]) => out.glossary.push({ sec: s, t, d: def }));
          (m.references || []).forEach(r => out.refs.push({ sec: s, text: r.text, url: r.url }));
        } catch (e) { /* skip a section that fails to load */ }
      }));
      const ord = (a, b) => a.sec.ch.n - b.sec.ch.n || a.sec.m - b.sec.m;
      out.units.sort((a, b) => ord(a, b) || a.k - b.k); out.sims.sort(ord); out.refs.sort(ord);
      return out;
    })();
    return siteIndex;
  }
  function jumpTo(s, unitId) {
    try { if (unitId) sessionStorage.setItem('jump', unitId); } catch (e) { /* ignore */ }
    if (lecN === s.pid && !slides) { const u = units.find(x => x.dataset.id === unitId); if (u) u.scrollIntoView(); try { sessionStorage.removeItem('jump'); } catch (e) { /* ignore */ } }
    location.hash = secHash(s);
  }

  /* ===== search ===== */
  let sel = 0, results = [];
  async function runSearch(q) {
    const box = $('searchRes'); q = q.trim().toLowerCase();
    if (!q) { box.innerHTML = '<div class="search-empty">Type to search the notes, code and glossary terms.</div>'; results = []; return; }
    const idx = await buildIndex(), words = q.split(/\s+/);
    const pool = idx.units.concat(idx.glossary.map(g => ({ sec: g.sec, k: -1, title: g.t + ' (glossary)', text: g.d })));
    results = pool.map(r => {
      const t = (r.title + ' ' + r.text).toLowerCase();
      if (!words.every(w => t.includes(w))) return null;
      return Object.assign({ score: words.reduce((a, w) => a + (r.title.toLowerCase().includes(w) ? 5 : 1), 0) }, r);
    }).filter(Boolean).sort((a, b) => b.score - a.score).slice(0, 25);
    sel = 0;
    box.innerHTML = results.length ? results.map((r, i) => {
      const t = r.text, p = Math.max(0, t.toLowerCase().indexOf(words[0])), snip = (p > 40 ? '…' : '') + t.slice(Math.max(0, p - 40), p + 110) + '…';
      const mark = x => words.reduce((h, w) => h.replace(new RegExp('(' + w.replace(/[.*+?^${}()|[\]\\]/g, '\\$&') + ')', 'ig'), '<mark>$1</mark>'), esc(x));
      return `<a href="${secHash(r.sec)}" data-i="${i}" class="${i === 0 ? 'sel' : ''}"><b>${mark(r.title)}</b><small>${esc(r.sec.pid)} ${esc(r.sec.title)} · ${mark(snip)}</small></a>`;
    }).join('') : '<div class="search-empty">No matches.</div>';
    box.querySelectorAll('a').forEach(a => (a.onclick = e => { e.preventDefault(); go(results[+a.dataset.i]); }));
  }
  function go(r) {
    if (!r) return;
    closeSearch();
    if (r.k === -1) { location.hash = '#glossary'; return; }
    jumpTo(r.sec, r.id);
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

  /* ===== glossary, references, simulation index ===== */
  async function renderGlossary() {
    const idx = await buildIndex();
    const rows = idx.glossary.slice().sort((a, b) => a.t.localeCompare(b.t));
    $('glossList').innerHTML = rows.map(r => `<div><b>${esc(r.t)}</b><span>${esc(r.d)}</span><a href="${secHash(r.sec)}">${esc(r.sec.pid)}</a></div>`).join('') || '<div>No terms yet.</div>';
  }
  const byChapter = (items, row) => CHAPTERS.filter(c => c.n).map(c => {
    const mine = items.filter(x => x.sec.ch === c);
    return mine.length ? `<h2>Chapter ${c.n} · ${esc(c.title)}</h2>` + row(mine) : '';
  }).join('');
  async function renderReferences() {
    const idx = await buildIndex();
    $('refList').innerHTML = byChapter(idx.refs, mine => {
      const seen = new Set();
      return '<ol class="refs">' + mine.filter(r => !seen.has(r.text) && seen.add(r.text)).map(r => `<li>${esc(r.text)}${r.url && /^https:\/\//.test(r.url) ? ` <a href="${esc(r.url)}" target="_blank" rel="noopener">link</a>` : ''} <a class="where" href="${secHash(r.sec)}">${esc(r.sec.pid)}</a></li>`).join('') + '</ol>';
    }) || '<p class="sub">No references yet.</p>';
  }
  // License page: image credits come from img/CREDITS.md (one source), a markdown table rendered here.
  async function renderCredits() {
    const btn = $('citeCopy');
    if (btn && !btn.onclick) btn.onclick = () => {
      const t = $('citeText').textContent.replace(/\s+/g, ' ').trim();
      const done = () => { btn.textContent = 'Copied'; setTimeout(() => (btn.textContent = 'Copy citation'), 1600); };
      (navigator.clipboard ? navigator.clipboard.writeText(t) : Promise.reject()).then(done, () => { getSelection().selectAllChildren($('citeText')); });
    };
    const box = $('creditList');
    if (box.dataset.done) return;
    try {
      const md = await fetchText('img/CREDITS.md');
      const rows = md.split('\n').filter(l => /^\|/.test(l) && !/^\|\s*-/.test(l)).map(l => l.replace(/^\||\|\s*$/g, '').split('|').map(c => c.trim()));
      const cell = c => esc(c).replace(/https:\/\/[^\s,;)]+/g, u => `<a href="${u}" target="_blank" rel="noopener">${u.replace(/^https:\/\//, '')}</a>`);
      const [head, ...body] = rows;
      box.innerHTML = '<p>Each image is also credited in its caption. Images from other sources are used under their own licenses, listed here; they can be replaced by a redrawn figure if a rights holder asks.</p>'
        + '<div class="tw"><table class="credits"><thead><tr>' + head.map(h => `<th>${esc(h)}</th>`).join('') + '</tr></thead><tbody>'
        + body.map(r => '<tr>' + r.map(c => `<td>${cell(c)}</td>`).join('') + '</tr>').join('') + '</tbody></table></div>';
      box.dataset.done = '1';
    } catch (e) { box.innerHTML = '<p class="sub">The credits list could not be loaded.</p>'; }
  }
  async function renderLab() {
    const idx = await buildIndex();
    $('labList').innerHTML = byChapter(idx.sims, mine => '<div class="simlist">' + mine.map((x, i) => `<a href="${secHash(x.sec)}" data-sec="${esc(x.sec.pid)}" data-u="${esc(x.id)}"><b>${esc(x.title)}</b><span>${esc(x.sec.pid)} ${esc(x.sec.title)}</span></a>`).join('') + '</div>') || '<p class="sub">No simulations yet.</p>';
    $('labList').querySelectorAll('a[data-u]').forEach(a => (a.onclick = e => { e.preventDefault(); jumpTo(READY.find(s => s.pid === a.dataset.sec), a.dataset.u); }));
  }

  /* ===== home ===== */
  function renderHome() {
    const c = featured;
    if (c) {
      $('wkLbl').textContent = weekNow < 1 ? `Sample chapter · Chapter ${c.n} · class starts ${COURSE.firstClass}` : (isNowCh(c) ? 'This week · Chapter ' + c.n : 'Coming up · Chapter ' + c.n) + ' · ' + weeksText(c);
      $('wkTitle').textContent = c.title;
      $('wkDesc').textContent = c.desc || '';
      $('wkChips').innerHTML = `<span class="chip m">${c.readySecs.length} section${c.readySecs.length === 1 ? '' : 's'}</span><span class="chip m">simulations</span><span class="chip m">runnable Python</span><span class="chip">slides</span>`;
      $('wkNotes').href = '#lecture-' + c.n; $('wkSlides').href = secHash(c.readySecs[0] || c.sections[0], true);
    }
    // schedule grouped by part, in the part colors of the sidebar; exams are not listed
    const PCOL = ['--p-teal', '--p-blue', '--p-purple', '--p-orange', '--p-gold'];
    const partRow = (p, pi) => `<tr class="part" style="--pc:var(${PCOL[pi % PCOL.length]})"><td colspan="3">${esc(p.title)}</td></tr>`;
    const schedRow = x => {
      const nr = x.readySecs.length, total = (x.sections || []).length;
      const read = nr && x.readySecs.every(s => Progress.has('read', s.pid));
      const isNow = isNowCh(x);
      const status = x.review ? '<span class="st">Self-paced</span>' : isNow ? '<span class="st live">● This week</span>' : read ? '<span class="st read">✓ Read</span>' : nr ? '<span class="st">Notes ready</span>' : x.w && x.w[1] < weekNow ? '<span class="st">Done</span>' : '<span class="st">Upcoming</span>';
      const chips = x.exam ? '<span class="chip due">exam</span>' : (nr ? `<span class="chip">${nr}${nr < total ? ' of ' + total : ''} sections</span><span class="chip">slides</span><span class="chip m">Python</span>` : '<span class="chip">notes</span>');
      return `<tr class="${isNow ? 'now' : ''}${x.exam ? ' exam' : ''}"><td class="tt">${x.n ? `<span class="cn">${x.n}</span>` : ''}${nr ? `<a href="#lecture-${x.n}">${esc(x.title)}</a>` : esc(x.title)}${x.topics ? `<div class="topics">${esc(x.topics)}</div>` : ''}</td><td><div class="chips">${chips}</div></td><td>${status}</td></tr>`;
    };
    $('schedBody').innerHTML = PLAN.parts.map((p, pi) => partRow(p, pi) + p.chapters.map(k => chByN(k)).filter(Boolean).map(x => schedRow(x).replace('<tr class="', `<tr style="--pc:var(${PCOL[pi % PCOL.length]})" class="`)).join('')).join('');
    const nRead = READY.filter(s => Progress.has('read', s.pid)).length, nEx = Progress.count('ex');
    const pct = READY.length ? Math.round(100 * nRead / READY.length) : 0;
    $('progBox').innerHTML = `<p style="margin:0;color:var(--ink-2)">${nRead} of ${READY.length} sections read · ${nEx} exercise${nEx === 1 ? '' : 's'} passed</p><div class="prog"><i style="width:${pct}%"></i></div><p style="margin:8px 0 0;font-size:12px;color:var(--ink-2)">Saved in this browser.</p>`;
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
    if (typeof syncPill === 'function') syncPill();
  }
  const toggleTool = t => { Ink.setTool(Ink.tool === t ? null : t); if (Ink.tool) dock.classList.remove('closed'); };
  $('tPen').onclick = () => { if (Ink.tool) { Ink.setTool(null); dock.classList.add('closed'); } else { Ink.setTool('pen'); dock.classList.remove('closed'); } };
  $('tHl').onclick = () => toggleTool('hl');
  $('tEr').onclick = () => toggleTool('eraser');
  $('tUndo').onclick = () => Ink.undo();
  $('tClear').onclick = () => Ink.clear(slides ? [units[cur]] : null);
  $('inkW').onclick = () => Ink.setWidth(WIDTHS[(WIDTHS.indexOf(Ink.width) + 1) % WIDTHS.length]);
  dock.querySelectorAll('.sw').forEach(b => (b.onclick = () => { Ink.setColor(b.dataset.color); Ink.setTool('pen'); dock.classList.remove('closed'); }));

  /* ===== slide control pill (K2) ===== */
  const pill = $('sPill'), pmenu = $('pMenu');
  function syncPill() {
    const pill = $('sPill'), pmenu = $('pMenu');
    if (!pill || !pmenu) return;
    const t = Ink.tool, q = k => pill.querySelector(`[data-p="${k}"]`);
    q('pen').setAttribute('aria-pressed', String(t === 'pen')); q('hl').setAttribute('aria-pressed', String(t === 'hl')); q('er').setAttribute('aria-pressed', String(t === 'eraser'));
    pill.querySelectorAll('[data-c]').forEach(b => b.setAttribute('aria-pressed', String(t === 'pen' && b.dataset.c === Ink.color)));
    q('undo').disabled = !Ink.canUndo();
    q('notes').setAttribute('aria-pressed', $('sNotes').getAttribute('aria-pressed'));
    q('prev').disabled = cur === 0 && !nextSec(-1); q('next').disabled = cur >= units.length - 1 && !frags(units[cur] || document.body).some(f => !f.classList.contains('shown')) && !nextSec(1);
    pill.classList.toggle('pinned', !!t || !pmenu.hidden || pill.classList.contains('dragging'));
    pmenu.querySelector('[data-m="wbdel"]').hidden = !(units[cur] && units[cur].classList.contains('wb'));
    q('full').setAttribute('aria-label', root.classList.contains('fs') ? 'Leave full screen' : 'Full screen');
  }
  // The pill sits at the bottom by default; drag it by its grip (or pick in the ⋯ menu) to dock it at the top, left or right.
  const DOCKS = ['b', 't', 'l', 'r'];
  function setDock(d) {
    if (!DOCKS.includes(d)) d = 'b';
    DOCKS.forEach(x => pill.classList.toggle('dock-' + x, x === d));
    pmenu.querySelectorAll('[data-d]').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.d === d)));
    try { localStorage.setItem('entc689-pill-dock', d); } catch (e) { /* ignore */ }
  }
  try { setDock(localStorage.getItem('entc689-pill-dock') || 'b'); } catch (e) { setDock('b'); }
  pmenu.querySelectorAll('[data-d]').forEach(b => b.addEventListener('click', e => { e.stopPropagation(); setDock(b.dataset.d); }));
  (function dragPill() {
    let drag = null;
    const nearest = (x, y) => { const d = { l: x, r: innerWidth - x, t: y, b: innerHeight - y }; return Object.keys(d).reduce((a, k) => (d[k] < d[a] ? k : a), 'b'); };
    pill.addEventListener('pointerdown', e => {
      if (e.button !== 0 || e.target.closest('button, .pmenu, .pn')) return;
      e.preventDefault(); e.stopPropagation();
      drag = { id: e.pointerId, moved: false, x0: e.clientX, y0: e.clientY };
      pill.setPointerCapture(e.pointerId);
    });
    pill.addEventListener('pointermove', e => {
      if (!drag || e.pointerId !== drag.id) return;
      if (!drag.moved && Math.hypot(e.clientX - drag.x0, e.clientY - drag.y0) < 4) return;
      if (!drag.moved) { drag.moved = true; pmenu.hidden = true; pill.classList.add('dragging'); syncPill(); }
      pill.style.left = e.clientX + 'px'; pill.style.top = e.clientY + 'px';
    });
    const end = e => {
      if (!drag || e.pointerId !== drag.id) return;
      const moved = drag.moved; drag = null;
      pill.classList.remove('dragging'); pill.style.left = ''; pill.style.top = '';
      if (moved) setDock(nearest(e.clientX, e.clientY));
      syncPill();
    };
    pill.addEventListener('pointerup', end); pill.addEventListener('pointercancel', end);
  })();
  const pact = { prev: () => prev(), next: () => next(), toc: () => openOutline(), over: () => overview(), notes: () => $('sNotes').click(), pen: () => $('tPen').click(),
    wb: () => addWhiteboard(), hl: () => $('tHl').click(), er: () => $('tEr').click(), undo: () => Ink.undo(), clr: () => $('tClear').click(), full: () => $('sFull').click(),
    more: () => { pmenu.hidden = !pmenu.hidden; pill.querySelector('[data-p="more"]').setAttribute('aria-expanded', String(!pmenu.hidden)); } };
  pill.querySelectorAll('[data-p]').forEach(b => b.addEventListener('click', e => { e.stopPropagation(); pact[b.dataset.p](); syncPill(); }));
  // Click (or Enter on) a slide counter (the pill's or the top bar's) to type a slide number; Enter jumps there,
  // Esc or clicking away cancels.
  function editNum(pn) {
    pn = pn || $('pNum');
    if (!slides || pn.querySelector('input')) return;
    const inp = document.createElement('input');
    inp.type = 'number'; inp.min = 1; inp.max = units.length; inp.value = cur + 1; inp.inputMode = 'numeric';
    inp.setAttribute('aria-label', `Go to slide (1 to ${units.length})`);
    pn.textContent = ''; pn.appendChild(inp); pn.insertAdjacentHTML('beforeend', `<span class="sl"> / </span><i>${units.length}</i>`);
    pill.classList.add('pinned'); inp.focus(); inp.select();
    let done = false;
    const finish = go => {
      if (done) return; done = true;
      const v = Math.max(1, Math.min(units.length, parseInt(inp.value, 10)));
      if (go && v && v - 1 !== cur) show(v - 1, 'all');
      else show(cur, 'keep');
    };
    inp.addEventListener('keydown', e => { e.stopPropagation(); if (e.key === 'Enter') finish(true); else if (e.key === 'Escape') finish(false); });
    inp.addEventListener('blur', () => finish(false));
  }
  ['pNum', 'sCount'].forEach(id => {
    const n = $(id);
    n.addEventListener('click', e => { e.stopPropagation(); editNum(n); });
    n.addEventListener('keydown', e => { if ((e.key === 'Enter' || e.key === ' ') && e.target === n) { e.preventDefault(); editNum(n); } });
  });
  pill.querySelectorAll('[data-c]').forEach(b => b.addEventListener('click', () => { Ink.setColor(b.dataset.c); Ink.setTool('pen'); syncPill(); }));
  const tool = n => { const b = document.querySelector(`#toolsMenu [data-tool="${n}"]`); if (b) b.click(); };
  const mact = { wbdel: () => removeWhiteboard(), presenter: () => $('sPresenter').click(), blank: () => tool('blank'), white: () => tool('white'), spot: () => tool('spot'), timer: () => tool('t2'),
    print: () => { document.querySelector('.lecbar').classList.add('peek'); $('psBtn').click(); }, notesview: () => { location.hash = $('mNotes').getAttribute('href'); } };
  pmenu.querySelectorAll('[data-m]').forEach(b => b.addEventListener('click', e => { e.stopPropagation(); pmenu.hidden = true; mact[b.dataset.m](); syncPill(); }));
  document.addEventListener('pointerdown', e => { if (!pmenu.hidden && !pill.contains(e.target)) { pmenu.hidden = true; syncPill(); } }, true);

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
    if (k === 'Escape' && (!$('over').hidden || $('oDrawer').classList.contains('open'))) { overview(false); openOutline(false); return; }
    if (k === 'Escape' && slides && root.classList.contains('fs') && !document.fullscreenElement) { setFs(false); return; }
    if (slides) {
      if (k === 'm' || k === 'M') return openOutline();
      if (k === 'ArrowRight' || k === 'PageDown' || k === ' ') { e.preventDefault(); next(); return; }
      if (k === 'ArrowLeft' || k === 'PageUp') { e.preventDefault(); prev(); return; }
      if (k === 'n' || k === 'N') return $('sNotes').click();
      if (k === 'a' || k === 'A') return addWhiteboard();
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
  Feedback.onChange(() => { if (view === 'feedback') Feedback.renderPage($('v-feedback'), feedbackChapters()); });
  Feedback.connect();

  /* ===== redraw plumbing ===== */
  let rT = 0;
  window.addEventListener('resize', () => { clearTimeout(rT); rT = setTimeout(() => { if (slides) { sizeStage(); fitSlide(units[cur]); } if (view === 'lecture') redrawIn($('chap')); Ink.redrawAll(); }, 60); });
  G.onTheme(() => setTimeout(() => { redrawIn(document.body); Ink.redrawAll(); }, 40));
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(() => { if (slides) sizeStage(); redrawIn(document.body); });

  // Hooks for the automated audit (tools/audit.js): no effect on normal use.
  window.CourseDebug = { plan: PLAN, ready: READY, units: () => units, show, slidesOn: () => slides, instances };
  route();
})();
