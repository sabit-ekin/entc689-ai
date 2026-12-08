/* Course site: plan-driven chapters and sections, router, notes/slides, classroom tools,
   presenter view, search, glossary, references, simulation index, progress, print/save,
   pen dock, feedback wiring. The course plan itself lives in js/course-plan.js. */
(function () {
  'use strict';

  /* ===== course plan ===== */
  const PLAN = window.COURSE_PLAN;
  const COURSE = Object.assign({}, PLAN.course);
  const CHAPTERS = PLAN.chapters;
  const pad = n => String(n).padStart(2, '0');
  const VER = () => '?v=' + (window.SITE_VERSION || '');
  CHAPTERS.forEach(c => {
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
  // The site shows no term, dates or weeks, so it can be reused in any teaching setting (instructor, Nov 2026).
  const featured = CHAPTERS.find(c => c.readySecs.length && !c.review && !c.selfStudy) || CHAPTERS.find(c => c.readySecs.length);
  // The last section opened in this browser, for the home page's Continue card.
  const LKEY = 'entc689-last';
  const lastOpened = () => { try { const l = JSON.parse(localStorage.getItem(LKEY) || 'null'); const s = l && READY.find(x => x.pid === l.pid); return s ? { s, slides: !!l.slides } : null; } catch (e) { return null; } };

  const G = window.GD, $ = id => document.getElementById(id), root = document.documentElement;
  // iPad (which reports itself as a Mac) and iPhone, in Safari, Chrome or any other browser there
  const IOS = /iPad|iPhone|iPod/.test(navigator.userAgent) || (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1);
  const motion = () => !G.reducedMotion();
  const esc = s => String(s == null ? '' : s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  /* ===== progress (this browser) ===== */
  const PKEY = 'course-progress-v2';
  let prog = {};
  try { prog = JSON.parse(localStorage.getItem(PKEY) || '{}') || {}; } catch (e) { prog = {}; }
  // Progress can be switched off in this browser (instructor, Dec 2026: an instructor does not need it, students may).
  // While it is off nothing is recorded or shown; what was recorded before is kept for when it is switched back on.
  const PONKEY = 'course-progress-on';
  let progOn = true;
  try { progOn = localStorage.getItem(PONKEY) !== '0'; } catch (e) { /* ignore */ }
  window.Progress = {
    mark(kind, id) { if (!progOn) return; prog[kind] = prog[kind] || {}; if (prog[kind][id]) return; prog[kind][id] = Date.now(); try { localStorage.setItem(PKEY, JSON.stringify(prog)); } catch (e) { /* ignore */ } renderHome(); renderOtpProg(); },
    has(kind, id) { return progOn && !!(prog[kind] && prog[kind][id]); },
    count(kind) { return progOn ? Object.keys(prog[kind] || {}).length : 0; },
    on() { return progOn; },
    set(on) {
      progOn = !!on;
      try { localStorage.setItem(PONKEY, progOn ? '1' : '0'); } catch (e) { /* ignore */ }
      renderHome(); renderSideNav(); renderOtpProg();
    }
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
  // a failed fetch is dropped from the cache, so opening the page again retries it
  const fetchText = path => (cache[path] = cache[path] || fetch(path + VER()).then(r => { if (!r.ok) throw new Error(r.status); return r.text(); })
    .catch(e => { delete cache[path]; throw e; }));
  const fetchSection = s => fetchText(s.file);
  const coursePy = () => fetchText('py/course.py').catch(() => '# course.py could not be loaded\n');
  function parseMeta(html) {
    const m = html.match(/<script type="application\/json" class="lecture-meta">([\s\S]*?)<\/script>/);
    try { return m ? JSON.parse(m[1]) : {}; } catch (e) { console.warn('lecture-meta is not valid JSON'); return {}; }
  }
  // resolves true when the script ran, false when it failed (callers carry on without it); a failure is not cached
  // and its tag is removed, so the next call loads it again
  const loaded = {};
  const loadScript = src => (loaded[src] = loaded[src] || new Promise(res => {
    const s = document.createElement('script');
    s.src = src + VER(); s.onload = () => res(true);
    s.onerror = () => { console.warn('Could not load ' + src); delete loaded[src]; s.remove(); res(false); };
    document.head.appendChild(s);
  }));

  /* ===== state ===== */
  let view = 'home', slides = false, sec = null, lecN = null, units = [], cur = 0, meta = {};
  let loadTok = 0, loadFailed = null;   // the section load in flight (newest wins) and a section whose load failed
  const instances = new Map();   // element -> widget instance
  const ctx = { instanceOf: el => (el ? instances.get(el) : null) };
  // Inline formulas wider than a phone column (about 34ex, read from the SVG MathJax
  // writes, so it works for hidden units too) get .mjx-long; on narrow screens
  // index.html lets only those scroll sideways instead of widening the page.
  function markLongMath(root) {
    root.querySelectorAll('mjx-container:not([display="true"])').forEach(m => {
      if (m.closest('.eq, svg.fig')) return;
      const svg = m.querySelector(':scope > svg');
      const wa = svg ? svg.getAttribute('width') || '' : '';
      if (/ex$/.test(wa) && parseFloat(wa) > 34) m.classList.add('mjx-long');
    });
  }
  function initWidgets(scope) {
    scope.querySelectorAll('[data-widget]').forEach(el => {
      if (instances.has(el)) return;
      const f = window.Widgets && window.Widgets[el.dataset.widget];
      if (!f) { el.innerHTML = '<div class="soon-note">This simulation could not load.</div>'; el.dataset.widgetError = 'missing'; return; }
      try { instances.set(el, f(el, ctx) || { redraw() {} }); addDetails(el); } catch (e) { console.error(e); el.innerHTML = '<div class="soon-note">This simulation failed to start.</div>'; el.dataset.widgetError = 'crashed'; }
    });
  }
  // "Details" on every simulation, slides only (instructor, Dec 2026; hidden in the notes by CSS, where the same text
  // already sits under the simulation): a panel over the right part of the simulation with the unit's notes text.
  // The panel is absolutely placed: no height change.
  function addDetails(el) {
    const head = el.querySelector(':scope > .bench-h'), unit = el.closest('.unit');
    if (!head || !unit || head.querySelector('.bench-det')) return;
    const notes = () => [...unit.querySelectorAll(':scope > p.notes-only, :scope > ul.notes-only, :scope > ol.notes-only')];
    if (!notes().length) return;
    const b = document.createElement('button');
    b.type = 'button'; b.className = 'bench-det'; b.setAttribute('aria-expanded', 'false');
    // The icon is a styled <i>, not an <svg>: widgets look up their own drawing with el.querySelector('svg') after a click,
    // and an icon svg here, earlier in the DOM, would be found first.
    b.innerHTML = '<i class="bd-ico" aria-hidden="true">i</i><span>Details</span>';
    head.appendChild(b);
    let panel = null;
    const close = () => { if (!panel) return; panel.hidden = true; b.setAttribute('aria-expanded', 'false'); b.querySelector('span').textContent = 'Details'; b.focus(); };
    b.onclick = () => {
      if (panel && !panel.hidden) { close(); return; }
      if (!panel) {
        panel = document.createElement('div'); panel.className = 'bench-more'; panel.setAttribute('role', 'region'); panel.setAttribute('aria-label', 'Details about this simulation');
        panel.innerHTML = '<div class="bm-h"><b>About this simulation</b><button type="button" class="bm-x" aria-label="Close details">Close</button></div><div class="bm-b"></div>';
        notes().forEach(n => { const c = n.cloneNode(true); c.classList.remove('notes-only'); panel.querySelector('.bm-b').appendChild(c); });
        panel.querySelector('.bm-x').onclick = close;
        panel.addEventListener('keydown', e => { if (e.key === 'Escape') { e.stopPropagation(); close(); } });
        el.appendChild(panel);
      }
      panel.style.top = head.offsetHeight + 'px';
      panel.hidden = false; b.setAttribute('aria-expanded', 'true'); b.querySelector('span').textContent = 'Hide details';
      panel.querySelector('.bm-b').scrollTop = 0; panel.querySelector('.bm-x').focus();
    };
  }
  function destroyWidgets(scope) {
    [...instances.keys()].forEach(el => { if (!scope || scope.contains(el)) { const i = instances.get(el); try { i.destroy && i.destroy(); } catch (e) { /* ignore */ } instances.delete(el); } });
  }
  const redrawIn = scope => instances.forEach((inst, el) => { if (scope.contains(el)) { try { inst.redraw(); } catch (e) { /* ignore */ } } });

  /* ===== router ===== */
  const VIEWS = ['home', 'lecture', 'playgrounds', 'play', 'lab', 'glossary', 'references', 'resources', 'review', 'icons', 'license', 'guide', 'presenter', 'vote', 'feedback'];
  async function route() {
    const h = location.hash || '#home';
    let m;
    closeMenus();
    if ((m = h.match(/^#lecture-(\d+)(?:-(\d+))?(-slides)?$/))) { await showSection(+m[1], m[2] ? +m[2] : 0, !!m[3]); return; }
    if ((m = h.match(/^#presenter-(\d+)-(\d+)$/))) { setView('presenter'); startPresenter(+m[1], +m[2]); return; }
    if ((m = h.match(/^#vote-([\w-]+)$/))) { setView('vote'); startVote(m[1]); return; }
    if ((m = h.match(/^#review-(\d+)$/))) { setView('review'); renderReview(+m[1]); return; }
    if ((m = h.match(/^#play-([\w-]+)(?:\?(.*))?$/))) { setView('play'); renderPlay(m[1], m[2] || ''); return; }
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
    if (v === 'home') renderHome();
    if (v !== 'play') closePlay();
    if (v === 'playgrounds') renderPlaygrounds();
    if (v === 'lab') renderLab();
    if (v === 'glossary') renderGlossary();
    if (v === 'references') renderReferences();
    if (v === 'resources') renderResources();
    if (v === 'icons') renderIcons();
    if (v === 'license') renderCredits();
    if (v === 'feedback') Feedback.renderPage($('v-feedback'), feedbackChapters());
    // "Ask or comment" on every page, not only in the notes (instructor, Dec 2026); a lab and a review part set their own in renderPlay / renderReview
    if (PAGE_FB[v]) Feedback.attachPage(v === 'home' ? document.querySelector('#v-home .home-brand > div') : document.querySelector('#v-' + v + ' .page'), { id: 'page:' + v, title: PAGE_FB[v] });
    if (v !== 'lecture') window.scrollTo(0, 0);
  }
  const PAGE_FB = { home: 'Home page', playgrounds: 'Playgrounds', lab: 'Interactives', glossary: 'Glossary', references: 'References', resources: 'Resources', icons: 'Icons', license: 'License and credits', guide: 'Authoring guide' };
  const feedbackChapters = () => CHAPTERS.filter(c => c.n).map(c => ({ n: c.n, title: c.title, file: c.readySecs.length > 0 }));
  window.addEventListener('hashchange', route);
  const navCh = document.querySelector('[data-nav="lecture"]');
  const syncNavCh = () => { const l = lastOpened(); if (navCh && (l || featured)) navCh.href = l ? '#lecture-' + l.s.ch.n : '#lecture-' + featured.n; };
  syncNavCh();

  /* ===== section view ===== */
  // The unit being read in the notes: the last one whose top is above 30% of the window height.
  function unitInView() {
    const line = innerHeight * 0.3; let k = 0;
    units.forEach((u, i) => { if (u.offsetParent && u.getBoundingClientRect().top <= line) k = i; });
    return k;
  }
  // the unit a search result asked for (set by jumpTo), read once and cleared, so it never fires on a later page
  function takeJump() {
    let id = null;
    try { id = sessionStorage.getItem('jump'); sessionStorage.removeItem('jump'); } catch (e) { /* ignore */ }
    return (id && units.find(u => u.dataset.id === id)) || null;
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
    if (s && s.ready) { try { localStorage.setItem(LKEY, JSON.stringify({ pid: s.pid, slides })); } catch (e) { /* storage unavailable */ } }
    const base = s ? secHash(s) : '#lecture-' + n;
    $('mNotes').href = base; $('mSlides').href = base + '-slides';
    $('mNotes').toggleAttribute('aria-current', !slides); $('mSlides').toggleAttribute('aria-current', slides);
    document.querySelectorAll('.seg [aria-current]').forEach(a => a.setAttribute('aria-current', 'page'));
    // breadcrumb: the full path, every part a link (instructor, Nov 2026)
    const chTxt = `Chapter ${n}${c ? ' · ' + c.title : ''}`, secTxt = s ? `${s.pid} ${s.title}` : '';
    // styled as chips (instructor, Nov 2026): Home icon, the chapter in its part's color, the section in maroon
    const crSep = '<svg class="cr-sep" viewBox="0 0 24 24" aria-hidden="true"><path d="M9 6l6 6-6 6"/></svg>';
    const pIdx = Math.max(0, PLAN.parts.findIndex(p => p.chapters.includes(n)));
    const pCol = ['--p-teal', '--p-blue', '--p-purple', '--p-orange', '--p-gold'][pIdx % 5];
    const chFirst = c && c.sections ? (c.readySecs[0] || c.sections[0]) : null;   // the chapter chip opens the chapter's first section
    $('crumb').innerHTML = `<a class="cr-home" href="#home" aria-label="Home" title="Home"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 11l9-7 9 7"/><path d="M5 10v10h5v-6h4v6h5V10"/></svg></a>${crSep}`
      + `<a class="cr-ch" style="--pc:var(${pCol})" title="${esc(chTxt)}: go to its start" href="${chFirst ? secHash(chFirst, slides) : '#lecture-' + n + (slides ? '-slides' : '')}"${chFirst ? ` data-start="${esc(chFirst.pid)}"` : ''}${s ? '' : ' aria-current="page"'}><b>Ch ${n}</b><span>${esc(c ? c.title : '')}</span></a>`
      + (s ? `${crSep}<a class="cr-sec" title="${esc(secTxt)}: go to its start" href="${secHash(s, slides)}" data-start="${esc(s.pid)}" aria-current="page"><b>${esc(s.pid)}</b><span>${esc(s.title)}</span></a>` : '');
    $('crumb').title = ['Home', chTxt, secTxt].filter(Boolean).join(' / ');
    const pid = s ? s.pid : 'ch' + n;
    if (lecN !== pid || loadFailed === pid) {   // a section whose file or scripts failed loads again when reopened
      lecN = pid; sec = s; loadFailed = null;
      const tok = ++loadTok;
      destroyWidgets($('chap')); $('chap').innerHTML = ''; units = []; meta = {};
      renderSideNav();
      const soon = msg => { $('chap').innerHTML = `<section class="unit" data-id="soon-${esc(pid)}" data-title="Coming soon"><h2>${s ? esc(s.pid + ' ' + s.title) : 'Chapter ' + n + (c ? ': ' + esc(c.title) : '')}</h2><p>${msg}</p></section>`; };
      if (!s || !s.ready) soon('These notes are not published yet.');
      else {
        $('chap').innerHTML = '<div class="soon-note">Loading…</div>';
        try {
          const [html, ...ok] = await Promise.all([fetchSection(s), ...(c.scripts || []).map(loadScript)]);
          if (tok !== loadTok) return;   // another route started while this one was loading
          meta = parseMeta(html);
          $('chap').innerHTML = html;
          if (!ok.every(Boolean)) loadFailed = pid;   // shown without some simulations; reopening retries their scripts
        } catch (e) {
          if (tok !== loadTok) return;
          loadFailed = pid;
          soon('This section could not be loaded. Check your connection, then open it again.');
        }
      }
      setupSection(c, s);
      let saved = null;
      try { saved = sessionStorage.getItem('slide-' + pid); } catch (e) { /* ignore */ }
      cur = saved === 'last' ? units.length - 1 : (+(saved || 0) || 0);   // 'last': arrived here with Previous from the next section
      if (cur >= units.length || cur < 0) cur = 0;
      if (!slides) {
        const target = takeJump();
        if (target) setTimeout(() => target.scrollIntoView(), 120); else window.scrollTo(0, 0);
      }
    } else renderSideNav();
    // a search result in the open section (chosen from its slides) wins over the slide position the notes would restore
    const jumpU = switchTo === 'notes' ? takeJump() : null;
    if (jumpU) requestAnimationFrame(() => jumpU.scrollIntoView());
    if (switchTo === 'slides') cur = Math.max(0, Math.min(units.length - 1, fromUnit));
    if (slides) { sizeStage(); show(cur, switchTo === 'slides' ? 'all' : 'keep'); }
    else { units.forEach(u => { u.classList.remove('cur'); u.style.fontSize = ''; }); }
    if (switchTo === 'notes' && !jumpU && units[fromUnit]) {
      const u = units[fromUnit];
      requestAnimationFrame(() => window.scrollTo({ top: u.getBoundingClientRect().top + scrollY - 120, behavior: 'auto' }));
    }
    requestAnimationFrame(() => { redrawIn($('chap')); Ink.redrawAll(); });
    syncDock();
  }

  // Breadcrumb chips go to the START (instructor, Nov 2026): the chapter chip to the top / first slide of the chapter's
  // first section, the section chip to the top / first slide of this section, also when you are already there.
  $('crumb').addEventListener('click', e => {
    const a = e.target.closest('a[data-start]'); if (!a) return;
    const pid = a.dataset.start;
    if (pid === lecN && units.length) {
      e.preventDefault();
      if (location.hash !== a.getAttribute('href')) history.replaceState(null, '', a.getAttribute('href'));
      if (slides) show(0, 0); else window.scrollTo(0, 0);
      return;
    }
    try { sessionStorage.setItem('slide-' + pid, '0'); } catch (err) { /* ignore */ }   // do not restore the last slide seen there
  });

  // Outline: chapter > section (the unit with an <h2>) > subsection (<h3 class="sub">). Numbers are automatic.
  // Headings are numbered here. All units marked .py (everything after the take-aways) form ONE
  // subsection, "Python (self-study)": they share its number and appear once in the contents.
  const ACT = (k, ink) => (window.ActIcon ? window.ActIcon(k, ink) : '');   // activity icons (js/icons-data.js)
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
        // the subsection is titled "Python (self-study)" (instructor, Nov 2026); the unit's own title becomes its subtitle
        u.classList.toggle('pyfirst', first); h.classList.add('pysub');
        if (!u.querySelector(':scope > .pyhead')) h.insertAdjacentHTML('beforebegin', `<div class="pyhead" role="heading" aria-level="3"><span class="no">${esc(pyNo)}</span>${ACT('py')}Python (self-study)</div>`);
        return;
      }
      if (h3 && !h3.querySelector('.aic')) {
        const t = (u.dataset.title || '').toLowerCase();
        const k = t.startsWith('check your understanding') ? 'check' : (t === 'take-aways' || t === 'takeaways') ? 'take' : t === 'practice' ? 'ex' : '';
        if (k) span.insertAdjacentHTML('afterend', ACT(k));
      }
      const no = h2 ? s.pid : s.pid + '.' + (++sub);
      u.dataset.level = h2 ? '1' : '2';
      span.textContent = no; u.dataset.no = no;
    });
  }
  // Section maps (.secmap): every [data-unit] entry shows that unit's number and opens it (the slide, or its place in the notes).
  function linkMaps() {
    $('chap').querySelectorAll('.secmap [data-unit]').forEach(el => {
      const k = units.findIndex(u => u.dataset.id === el.dataset.unit); if (k < 0) return;
      const no = el.querySelector('.secno'); if (no) no.textContent = units[k].dataset.no || '';
      el.setAttribute('role', 'link'); el.tabIndex = 0;
      el.setAttribute('aria-label', 'Go to ' + (units[k].dataset.no || '') + ' ' + (units[k].dataset.title || ''));
      const go = e => { e.preventDefault(); e.stopPropagation(); if (slides) { show(k, 'all'); return; } const bar = (document.querySelector('.appbar') || {}).offsetHeight || 0; window.scrollTo({ top: units[k].getBoundingClientRect().top + scrollY - bar - 12, behavior: motion() ? 'smooth' : 'auto' }); };
      el.onclick = go; el.onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') go(e); };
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
    // the section number and short name, then the page number: "1.1 What is AI · 3 / 20" (instructor, Nov 2026)
    const short = sec ? `${sec.pid} ${sec.short || sec.title.split(':')[0]}` : '';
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
  // Remove every added page in this section; stay on the same slide, or on the slide a removed page followed.
  function removeAllWhiteboards() {
    const wbs = units.filter(u => u.classList.contains('wb'));
    if (!wbs.length) return;
    let keep = units[cur]; while (keep && keep.classList.contains('wb')) keep = keep.previousElementSibling;
    const same = keep === units[cur];
    Ink.clear(wbs); wbSave([]); wbs.forEach(u => u.remove());
    units = [...$('chap').querySelectorAll('.unit')];
    footNums(); show(Math.max(0, units.indexOf(keep)), same ? 'keep' : 'all');
  }
  // A delete that would lose drawings takes a second click within 3 s: the first click turns the button red.
  function confirmClick(btn, needed, label, act) {
    if (!needed || btn.classList.contains('armed')) { clearTimeout(btn._arm); btn.classList.remove('armed'); if (btn._label) btn.textContent = btn._label; act(); return true; }
    btn.classList.add('armed');
    if (label) { btn._label = btn.textContent; btn.textContent = label; } else btn.title = 'Click again to delete';
    clearTimeout(btn._arm);
    btn._arm = setTimeout(() => { btn.classList.remove('armed'); if (btn._label) btn.textContent = btn._label; if (!label) btn.title = btn.getAttribute('aria-label'); }, 3000);
    return false;
  }

  // Chapter opener (instructor's design F, Dec 2026): the course map across the top, then the part, chapter number,
  // title, description and the chapter's sections as links; a large outlined chapter number behind. Built from the plan.
  function chapterOpener(c) {
    const PCOL = ['teal', 'blue', 'purple', 'orange', 'gold'], ROMAN = ['I', 'II', 'III', 'IV', 'V', 'VI', 'VII', 'VIII'];
    const pv = k => `--pc:var(--p-${PCOL[k % 5]});--ps:var(--p-${PCOL[k % 5]}-soft)`;
    const pi = Math.max(0, PLAN.parts.findIndex(p => p.chapters.includes(c.n))), part = PLAN.parts[pi];
    const nCh = CHAPTERS.filter(x => x.n).length;
    // every dot opens that chapter's first slide, every part label its first chapter (instructor, Dec 2026)
    const startOf = n => { const ch = CHAPTERS.find(x => x.n === n); return ch && (ch.sections || []).find(x => x.ready); };
    const dot = n => {
      const ch = CHAPTERS.find(x => x.n === n), st = startOf(n), cls = n === c.n ? 'here' : n < c.n ? 'done' : '', tip = `Chapter ${n}: ${ch ? ch.title : ''}`;
      return st ? `<a class="${cls}" href="${secHash(st, true)}" title="${esc(tip)}" aria-label="${esc(tip)}"${n === c.n ? ' aria-current="page"' : ''}>${n}</a>`
        : `<i class="${cls} off" title="${esc(tip)} (coming soon)">${n}</i>`;
    };
    const lab = p => { const n = p.chapters.find(startOf); return n ? `<a class="co-lab" href="${secHash(startOf(n), true)}" title="${esc(p.title)}: go to its first chapter">${esc(p.title)}</a>` : `<div class="co-lab">${esc(p.title)}</div>`; };
    const track = PLAN.parts.map((p, k) => `<div class="co-seg${k === pi ? ' on' : ''}" style="--n:${p.chapters.length};${pv(k)}">${lab(p)}<div class="co-bar"></div>`
      + `<div class="co-dots">${p.chapters.map(dot).join('')}</div></div>`).join('');
    const secs = c.sections.map(x => x.ready ? `<a href="${secHash(x, true)}">${esc(x.pid)} ${esc(x.short || x.title)}</a>` : `<span class="off">${esc(x.pid)} ${esc(x.short || x.title)}</span>`).join('');
    const u = document.createElement('section');
    u.className = 'unit chopen'; u.dataset.id = `c${pad(c.n)}-opener`; u.dataset.title = `Chapter ${c.n}`; u.setAttribute('style', pv(pi));
    u.innerHTML = `<div class="co-bg" aria-hidden="true">${String(c.n).padStart(2, '0')}</div>`
      + `<nav class="co-track" aria-label="Course map: chapter ${c.n} of ${nCh}, in part ${ROMAN[pi]}, ${esc(part.title)}">${track}</nav>`
      + `<div class="co-body"><div class="co-kick">Part ${ROMAN[pi]} · ${esc(part.title)}</div><div class="co-k2">Chapter ${c.n}</div>`
      + `<p class="co-title" role="heading" aria-level="1">${esc(c.title)}</p><div class="co-rule"></div>`
      + (c.desc ? `<p class="co-desc">${esc(c.desc)}</p>` : '') + `<nav class="co-secs" aria-label="Sections of chapter ${c.n}">${secs}</nav></div>`;
    return u;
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
      if (!headUnit.querySelector('.kick')) headUnit.insertAdjacentHTML('afterbegin', `<div class="kick">Chapter ${c.n} · ${esc(c.title)}</div>`);
      // the first section of a chapter opens its slides with a chapter-opener slide (slides only, like whiteboard pages)
      if (c.sections[0] === s && !chap.querySelector('.unit.chopen')) chap.prepend(chapterOpener(c));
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
        ex.insertAdjacentHTML('afterbegin', `<div class="ex-h">${ACT('we')}<span class="ex-tag">Example ${esc(no)}</span><span class="ex-tt">${esc(ex.dataset.title || '')}</span></div>`);
        const sol = ex.querySelector(':scope > .ex-sol');
        if (!sol) return;
        sol.insertAdjacentHTML('afterbegin', `<div class="ex-lbl">${ACT('sol', 'var(--p-slate)')}Solution</div>`);
        const b = document.createElement('button'); b.type = 'button'; b.className = 'ex-tog'; b.innerHTML = `${ACT('sol', 'var(--p-slate)')}<span class="blbl">Show solution</span>`; b.setAttribute('aria-expanded', 'false');
        sol.before(b); ex.classList.add('closed');
        if (!ex.closest('.notes-only')) sol.classList.add('f');
        b.onclick = () => { const open = ex.classList.toggle('closed') === false; b.querySelector('.blbl').textContent = open ? 'Hide solution' : 'Show solution'; b.setAttribute('aria-expanded', String(open)); if (open) redrawIn(sol); };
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
      linkMaps();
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
    // looping animations (GIFs) show a still first: <img src="still.png" data-anim="anim.gif">. A Play / Pause
    // button over the image swaps the two; with reduced motion there is no button and the still stays.
    chap.querySelectorAll('img[data-anim]').forEach(img => {
      if (G.reducedMotion() || img.dataset.animReady) return;
      img.dataset.animReady = '1';
      const still = img.getAttribute('src'), host = img.closest('figure') || img.parentNode;
      host.classList.add('anim-host');
      const b = document.createElement('button');
      b.type = 'button'; b.className = 'anim-btn';
      const set = on => { img.src = on ? img.dataset.anim : still; b.textContent = on ? 'Pause' : 'Play'; b.setAttribute('aria-pressed', String(on)); b.setAttribute('aria-label', (on ? 'Pause' : 'Play') + ' the animation'); };
      b.onclick = () => set(img.getAttribute('src') === still);
      set(false);
      img.insertAdjacentElement('afterend', b);
    });
    initWidgets(chap);
    const mj = window.MathJax;
    if (mj && mj.startup && mj.startup.promise) mj.startup.promise.then(() => mj.typesetPromise([chap])).then(() => { markLongMath(chap); chap.dataset.typeset = lecN; Ink.redrawAll(); redrawIn(chap); }).catch(() => {});
    Ink.attach(units);
    Feedback.attach(units.filter(u => !u.classList.contains('wb') && !u.classList.contains('chopen')), c ? { n: c.n, title: c.title } : { n: 0, title: '' });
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
    rail.innerHTML = `<div class="otp-prog" id="otpProg" hidden></div><div class="otp-h">On this page</div><div class="otp-l">${list}</div><a href="#" class="otp-top">Back to top</a>`;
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
    renderOtpProg();
    otpIO = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting && !slides) mark(e.target.dataset.level === '2' ? e.target.dataset.id : e.target.classList.contains('py') ? (units.find(x => x.classList.contains('py') && x.dataset.level === '2') || {}).dataset?.id : null); }), { rootMargin: '-15% 0px -75% 0px' });
    units.forEach(u => otpIO.observe(u));
  }

  // Progress in the right column of a section (only while progress is on): this section, its chapter, the course.
  function renderOtpProg() {
    const box = $('otpProg'); if (!box) return;
    if (!progOn || !sec) { box.hidden = true; box.innerHTML = ''; return; }
    const c = sec.ch, nr = c.readySecs.length, nDone = c.readySecs.filter(s => Progress.has('read', s.pid)).length;
    const nAll = READY.filter(s => Progress.has('read', s.pid)).length;
    const bar = (a, b, lbl) => { const pct = b ? Math.round(100 * a / b) : 0; return `<div class="prog" role="progressbar" aria-label="${lbl}" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${pct}"><i style="width:${pct}%"></i></div>`; };
    const read = Progress.has('read', sec.pid);
    box.hidden = false;
    box.innerHTML = `<div class="otp-h">Your progress</div>
      <p class="op-sec ${read ? 'ok' : ''}">${read ? '✓ You have read this section' : 'This section: not read yet'}</p>
      <p>Chapter ${c.n}: ${nDone} of ${nr} read</p>${bar(nDone, nr, 'Sections of this chapter read')}
      <p>Course: ${nAll} of ${READY.length} read</p>${bar(nAll, READY.length, 'Sections of the course read')}
      <p class="op-off"><a href="#home" data-progoff>Turn off progress</a></p>`;
    box.querySelector('[data-progoff]').onclick = e => { e.preventDefault(); Progress.set(false); };
  }

  // Sidebar: two levels (chapter, section). Clicking the open chapter collapses it; clicking again expands it.
  const navState = { ch: null, chOpen: true };
  function renderSideNav() {
    const cn = sec ? sec.ch.n : (lecN && +String(lecN).replace('ch', '')) || 0;
    if (navState.ch !== cn) { navState.ch = cn; navState.chOpen = true; }
    const PARTC = ['--p-teal', '--p-blue', '--p-purple', '--p-orange', '--p-gold'];
    $('sideNav').innerHTML = PLAN.parts.map((p, pi) => `<div class="ncard" style="--pc:var(${PARTC[pi % PARTC.length]})"><div class="nh">${esc(p.title)}<a class="nrev" href="#review-${pi + 1}" title="Mixed practice from every section of this part">Mixed review</a></div>` + p.chapters.map(k => {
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
  // Step-by-step reveal (the parts marked .f appear one click at a time) can be switched off in the pill's More menu:
  // then every slide opens with all of its content and Next goes straight to the next slide. Remembered per browser.
  let stepReveal = true;
  try { stepReveal = localStorage.getItem('slides-steps') !== 'off'; } catch (e) { /* storage unavailable */ }
  function setStepReveal(on) {
    stepReveal = on;
    try { localStorage.setItem('slides-steps', on ? 'on' : 'off'); } catch (e) { /* storage unavailable */ }
    if (slides && units[cur]) { if (!on) show(cur, 'all'); else syncPill(); }
  }
  function show(i, mode) {
    if (!units.length) return;
    if (!stepReveal && mode !== 'keep') mode = 'all';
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
    const shown = stepReveal ? frags(units[cur]).filter(f => f.classList.contains('shown')) : [];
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
          ? `<a class="odsec${isCur ? ' cur' : ''}" href="${secHash(s, true)}" data-pid="${esc(s.pid)}" data-s="${key}"><span class="on">${esc(s.pid)}</span><span>${esc(s.title)}</span></a>`
          : `<span class="odsec off" data-s="${key}"><span class="on">${esc(s.pid)}</span><span>${esc(s.title)}</span><span class="opn">soon</span></span>`;
        return row + (isCur ? `<div class="odslides">${slideRows()}</div>` : '');
      }).join('');
      return `<details class="odc" data-s="${esc((n + ' ' + c.title).toLowerCase())}"${n === curCh ? ' open' : ''}><summary><span class="on">${n}</span><span>${esc(c.title)}</span></summary>${secs || '<span class="odsec off"><span class="on"></span><span>Sections coming soon</span></span>'}</details>`;
    }).join('')).join('');
    $('oList').querySelectorAll('.odi').forEach(b => (b.onclick = () => { openOutline(false); show(+b.dataset.k, 'all'); }));
    // a section picked in the contents opens at its first slide, not where it was last left (instructor, Nov 2026)
    $('oList').querySelectorAll('a.odsec').forEach(a => a.addEventListener('click', e => {
      openOutline(false);
      try { sessionStorage.setItem('slide-' + a.dataset.pid, '0'); } catch (err) { /* ignore */ }
      if (sec && a.dataset.pid === sec.pid && slides) { e.preventDefault(); show(0, 'all'); }
    }));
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
    // (not while the pointer is in the bar or one of its menus, which reach below it)
    if (slides) { const bar = document.querySelector('.lecbar'); if (e.clientY < 30) bar.classList.add('peek'); else if (!bar.classList.contains('pin') && e.clientY > bar.offsetHeight + 30 && !(e.target.closest && e.target.closest('.lecbar'))) { bar.classList.remove('peek'); syncPill(); } }
  });
  // A touch screen has no mouse to reach the top edge: the pill's top-bar button or a swipe down from the top
  // of the slide shows the bar; a tap on the slide outside the bar hides it again.
  let swipeY = null;
  document.addEventListener('touchstart', e => { swipeY = slides && e.touches.length === 1 && e.touches[0].clientY < 60 ? e.touches[0].clientY : null; }, { passive: true });
  document.addEventListener('touchmove', e => {
    if (swipeY === null || Ink.tool) return;
    if (e.touches[0].clientY - swipeY > 40) { document.querySelector('.lecbar').classList.add('peek'); swipeY = null; syncPill(); }
  }, { passive: true });
  document.addEventListener('pointerdown', e => {
    if (!slides || e.pointerType === 'mouse' || !e.target.closest || e.target.closest('.lecbar, .spill, .menu')) return;
    const bar = document.querySelector('.lecbar');
    if (bar.classList.contains('peek')) { bar.classList.remove('peek', 'pin'); syncPill(); }
  }, true);
  document.addEventListener('fullscreenchange', () => setFs(!!document.fullscreenElement));
  $('sOver').onclick = () => overview();
  // Full screen: the browser's real full screen when it allows it; otherwise (embedded viewers, some app panes)
  // the same edge-to-edge presentation inside the window. Esc or F leaves it.
  const setFs = on => { root.classList.toggle('fs', on); root.classList.toggle('fs-mac', on && !!document.fullscreenElement && /Mac/i.test(navigator.platform || navigator.userAgent)); document.querySelector('.lecbar').classList.remove('peek', 'pin'); if (slides) { sizeStage(); fitSlide(units[cur]); onSlide(units[cur]); } syncPill(); };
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
    if (!w) { const l = $('sPresenter').querySelector('.bl'); l.textContent = 'Allow pop-ups'; $('sPresenter').title = 'Allow pop-ups, or open ' + hash; setTimeout(() => { l.textContent = 'Presenter'; }, 4000); }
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
    let built = false;
    ch.onmessage = e => {
      const d = e.data || {};
      if (d.info !== pid || built) return;   // the question is asked twice: build the page once, so a vote already sent stays
      built = true;
      box.innerHTML = `<div class="pk">Class poll</div><h2 class="pq" style="font-size:1.3em">${d.q}</h2>` + d.opts.map((o, k) => `<button data-k="${k}">${String.fromCharCode(65 + k)}. ${esc(o)}</button>`).join('') + '<p class="pstatus" id="vStat" aria-live="polite"></p>';
      box.querySelectorAll('button').forEach(b => (b.onclick = () => { ch.postMessage({ poll: pid, k: +b.dataset.k }); box.querySelectorAll('button').forEach(x => (x.disabled = true)); b.classList.add('sent'); $('vStat').textContent = 'Vote recorded. Thank you!'; }));
      const mj = window.MathJax;   // the question and options carry TeX: typeset them once they are on the page
      if (mj && mj.startup && mj.startup.promise) mj.startup.promise.then(() => mj.typesetPromise([box])).catch(() => {});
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
    // slides: a 16:9 page the size of one slide (960 x 540 CSS px) with no margin, so the slide fills it and the
    // browser prints no date or address lines over it
    // (iPad/iPhone use the printer's paper whatever @page says: landscape there, with slides as tall as that page)
    root.classList.toggle('print-tall', kind === 'slides' && IOS);
    // 960 px wide slides on landscape paper with no margin: Letter 11 x 8.5 in -> 742 px tall, A4 297 x 210 mm -> 679 px.
    // But the iPad also keeps its own page margins: at 730 px each slide spilled onto a second, nearly empty page.
    // 640 px fits a landscape Letter or A4 page even with half-inch margins.
    if (IOS) root.style.setProperty('--print-h', '640px');
    pageStyle.textContent = kind === 'slides' ? (IOS ? '@page { size: letter landscape; margin: 0; }' : '@page { size: 254mm 142.875mm; margin: 0; }') : '@page { margin: 16mm; }';
    document.head.appendChild(pageStyle);
    units.forEach(u => { u.style.fontSize = ''; u.style.removeProperty('--fk'); u.style.removeProperty('--gb'); });
    // a code cell that was never run prints as code only
    const noOut = [...document.querySelectorAll('#chap .cell')].filter(c => { const r = c.querySelector('.result'); return r && ![...r.children].some(k => !k.hidden && !k.classList.contains('run-status')); });
    noOut.forEach(c => c.classList.add('print-noout'));
    // widgets that animate show their finished state on paper (each may offer beforePrint/afterPrint)
    const pw = [...instances.values()].filter(i => i && i.beforePrint);
    pw.forEach(i => { try { i.beforePrint(); } catch (e) { /* ignore */ } });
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
    // On screen a Practice slide shows one card at a time. Printed as slides, the whole question list would be
    // cut off at the bottom of one 16:9 page, so each question gets a page of its own (copies of the slide,
    // removed again afterward). A page grows instead of clipping when a question and its solution are long.
    const pzClones = [], pzOrig = [];
    if (kind === 'slides') units.forEach(u => {
      const lis = [...u.querySelectorAll('div.practice .pz-print .pz-plist > li')];
      if (lis.length < 2) return;
      const tpl = u.cloneNode(true);
      tpl.querySelectorAll('.ink-layer, .ink-print').forEach(e => e.remove());
      tpl.removeAttribute('data-id');
      const foot = u.querySelector(':scope > .slidefoot > span:last-child');
      pzOrig.push([u, lis, foot, foot ? foot.textContent : '']);
      if (foot) foot.textContent += ` · question 1 of ${lis.length}`;
      u.classList.add('pz-pslide');
      let at = u;
      lis.forEach((li, i) => {
        if (i === 0) return;
        li.classList.add('pz-phide');
        const c = tpl.cloneNode(true); c.classList.add('pz-pslide');
        c.querySelectorAll('div.practice .pz-print .pz-plist > li').forEach((x, j) => { if (j !== i) x.remove(); });
        const ol = c.querySelector('.pz-plist'); if (ol) ol.start = i + 1;
        const f = c.querySelector(':scope > .slidefoot > span:last-child'); if (f) f.textContent += ` · question ${i + 1} of ${lis.length}`;
        at.after(c); at = c; pzClones.push(c);
      });
    });
    if (kind === 'slides') printFitAll();
    // printed notes: code lines wider than the page are scaled down to its width (not below 60%) instead of cut off
    const wideCode = [];
    if (kind !== 'slides') document.querySelectorAll('#chap .ed, #chap pre.static-code').forEach(w => {
      if (!w.offsetParent || w.scrollWidth <= w.clientWidth + 2) return;
      const inn = w.matches('.ed') ? w.querySelector('.ed-in') : w.querySelector('code');
      if (!inn) return;
      inn.classList.add('pblk'); inn.style.zoom = Math.max(0.6, w.clientWidth / w.scrollWidth); wideCode.push(inn);
    });
    return () => {
      wideCode.forEach(e => { e.style.zoom = ''; e.classList.remove('pblk'); });
      printUnsplit(); document.querySelectorAll('#chap .unit').forEach(u => { printUnfit(u); printUncells(u); });
      noOut.forEach(c => c.classList.remove('print-noout'));
      pw.forEach(i => { try { i.afterPrint && i.afterPrint(); } catch (e) { /* ignore */ } });
      pzClones.forEach(c => c.remove());
      pzOrig.forEach(([u, lis, foot, txt]) => { u.classList.remove('pz-pslide'); lis.forEach(li => li.classList.remove('pz-phide')); if (foot) foot.textContent = txt; });
      inkPics.forEach(([c, im]) => { im.remove(); c.classList.remove('print-hide'); });
      root.classList.remove('printing', 'print-slides', 'print-tall', 'print-no-ink', 'print-no-code', 'print-solutions');
      document.querySelectorAll('.reveal-target').forEach(t => { if (t.classList.contains('was-closed')) t.classList.remove('revealed'); t.classList.remove('was-open', 'was-closed'); });
      pageStyle.remove();
      slides = wasSlides; root.classList.toggle('slides', slides);
      if (slides) show(cur, 'keep'); else units.forEach(u => u.classList.remove('cur'));
      requestAnimationFrame(() => { redrawIn($('chap')); Ink.redrawAll(); });
    };
  }
  // Printed slides: each slide must fit its 16:9 page. First the text shrinks a little (as on screen, down to 84%);
  // if the slide is still too tall (a big figure, a widget, a long code cell) its blocks are zoomed down together,
  // centered, down to 45%. Only a slide that still does not fit grows onto a second page (print-grow).
  // Slides with room to spare grow their cards and lists as on screen (fitSlide).
  const flowKids = u => [...u.children].filter(c => !c.matches('.slidefoot, .ink-layer, .ink-print, .speaker') && getComputedStyle(c).display !== 'none' && getComputedStyle(c).position !== 'absolute');
  function printUnfit(u) {
    u.classList.remove('print-grow');
    u.querySelectorAll(':scope > .pfz').forEach(c => { c.classList.remove('pfz'); c.style.zoom = ''; c.style.width = ''; c.style.maxWidth = ''; });
    u.style.fontSize = ''; u.style.removeProperty('--fk'); u.style.removeProperty('--gb');
    u.querySelectorAll(':scope > .ccards[style]').forEach(c => (c.style.minHeight = ''));
    u.querySelectorAll('.pclip').forEach(e => { e.style.height = ''; e.classList.remove('pclip'); });
    u.querySelectorAll('.pblk').forEach(e => { e.style.zoom = ''; e.style.marginTop = ''; e.classList.remove('pblk'); });
    if (u.dataset.pfoot !== undefined) { const f = u.querySelector(':scope > .slidefoot > span:last-child'); if (f) f.textContent = u.dataset.pfoot; delete u.dataset.pfoot; }
    delete u.dataset.pfit;
  }
  function printFit(u) { fitHeight(u); fitCodeWidth(u); }
  // code lines wider than their box are scaled down to its width (not below 60%) instead of cut off at the right
  function fitCodeWidth(u) {
    if (getComputedStyle(u).display === 'none') return;
    u.querySelectorAll('.ed, pre.static-code').forEach(w => {
      if (!w.offsetParent || w.classList.contains('pclip') || w.scrollWidth <= w.clientWidth + 2) return;
      const inn = w.matches('.ed') ? w.querySelector('.ed-in') : w.querySelector('code');
      if (!inn) return;
      inn.classList.add('pblk'); inn.style.zoom = Math.max(0.6, w.clientWidth / w.scrollWidth);
    });
  }
  function fitHeight(u) {
    printUnfit(u);
    if (getComputedStyle(u).display === 'none' || u.classList.contains('chopen')) return;
    if (!u.querySelector('.exercise')) fitSlide(u);       // grows a roomy slide; shrinks text down to 64%
    if (!over(u)) return;
    u.style.fontSize = ''; u.style.removeProperty('--fk');
    let pct = 100;
    while (over(u) && pct > 84) { pct -= 4; u.style.fontSize = pct + '%'; u.style.setProperty('--fk', 100 / pct); }
    if (!over(u)) return;
    const kids = flowKids(u).filter(c => !c.matches('h2, h3.sub, .pyhead'));     // titles keep their size and place
    kids.forEach(c => { c.style.width = c.getBoundingClientRect().width + 'px'; c.style.maxWidth = 'none'; c.classList.add('pfz'); });
    let z = 1;
    while (over(u) && z > 0.45) { z = Math.round((z - 0.03) * 100) / 100; kids.forEach(c => (c.style.zoom = z)); }
    u.dataset.pfit = pct + '/' + z;
    // long code would be too small to read: split it over several copies of the slide instead ("code part 1 of 2")
    if (z < 0.62 && (splitCode(u) || splitCells(u) || splitList(u))) return;
    if (over(u)) u.classList.add('print-grow');
  }
  // a slide with two or more code blocks that do not fit together: one copy of the slide per block ("listing 1 of 2"),
  // each then fitted (or split) on its own
  function splitCells(u) {
    const cells = flowKids(u).filter(c => c.matches('.cell, .exercise'));
    if (cells.length < 2) return false;
    printUnfit(u);
    const tpl = u.cloneNode(true);
    tpl.querySelectorAll('.ink-layer, .ink-print').forEach(e => e.remove()); tpl.removeAttribute('data-id');
    const idx = cells.map(c => [...u.children].indexOf(c));
    const foot = u.querySelector(':scope > .slidefoot > span:last-child'), base = foot ? foot.textContent : '';
    if (foot) { u.dataset.pcfoot = base; foot.textContent = base + ` · listing 1 of ${cells.length}`; }
    cells.forEach((c, i) => { if (i) c.classList.add('pcell-hide'); });
    const made = [u];
    let at = u;
    for (let k = 1; k < cells.length; k++) {
      const c = tpl.cloneNode(true); c.classList.add('pcode-clone');
      idx.forEach((j, i) => { if (i !== k) c.children[j].classList.add('pcell-hide'); });
      const f = c.querySelector(':scope > .slidefoot > span:last-child'); if (f) f.textContent = base + ` · listing ${k + 1} of ${cells.length}`;
      at.after(c); at = c; codeClones.push(c); made.push(c);
    }
    made.forEach(m => { printFit(m); if (!m.dataset.pfit) m.dataset.pfit = 'listing'; });
    return true;
  }
  // a long reference list: as many references per copy of the slide as fit ("references 1 of 2"), numbering carried on
  function splitList(u) {
    const ol = u.querySelector('ol.refs'), lis = ol ? [...ol.children] : [];
    if (lis.length < 2) return false;
    printUnfit(u);
    u.style.fontSize = '84%'; u.style.setProperty('--fk', 100 / 84);
    const groups = []; let cur = [];
    lis.forEach(li => li.classList.add('pli-hide'));
    lis.forEach(li => {
      li.classList.remove('pli-hide');
      if (over(u) && cur.length) { cur.forEach(x => x.classList.add('pli-hide')); groups.push(cur); cur = []; }
      cur.push(li);
    });
    groups.push(cur);
    lis.forEach(li => li.classList.remove('pli-hide'));
    if (groups.length < 2) { printUnfit(u); return false; }
    const tpl = u.cloneNode(true);
    tpl.querySelectorAll('.ink-layer, .ink-print').forEach(e => e.remove()); tpl.removeAttribute('data-id');
    const foot = u.querySelector(':scope > .slidefoot > span:last-child'), base = foot ? foot.textContent : '';
    if (foot) { u.dataset.pcfoot = base; foot.textContent = base + ` · references 1 of ${groups.length}`; }
    const first = groups.map(g => lis.indexOf(g[0]));
    lis.forEach((li, i) => { if (i >= first[1]) li.classList.add('pli-hide'); });
    let at = u;
    for (let k = 1; k < groups.length; k++) {
      const c = tpl.cloneNode(true); c.classList.add('pcode-clone');
      const col = c.querySelector('ol.refs'), end = k + 1 < groups.length ? first[k + 1] : lis.length;
      [...col.children].forEach((li, i) => { if (i < first[k] || i >= end) li.remove(); });
      col.start = first[k] + 1;
      const f = c.querySelector(':scope > .slidefoot > span:last-child'); if (f) f.textContent = base + ` · references ${k + 1} of ${groups.length}`;
      at.after(c); at = c; codeClones.push(c);
    }
    u.dataset.pfit = 'refs ' + groups.length;
    return true;
  }
  function printUncells(u) {
    u.querySelectorAll('.pli-hide').forEach(c => c.classList.remove('pli-hide'));
    u.querySelectorAll(':scope > .pcell-hide').forEach(c => c.classList.remove('pcell-hide'));
    if (u.dataset.pcfoot !== undefined) { const f = u.querySelector(':scope > .slidefoot > span:last-child'); if (f) f.textContent = u.dataset.pcfoot; delete u.dataset.pcfoot; }
  }
  const codeClones = [];
  function splitCode(u) {
    // the code box: a Python editor (line numbers in a gutter) or a read-only listing
    const all = [...u.querySelectorAll('.ed, pre.static-code')];
    const wins = all.filter(e => e.offsetParent && (e.matches('pre') || e.querySelector('.ed-gutter')));
    if (wins.length !== 1) return false;
    printUnfit(u);
    u.style.fontSize = '88%'; u.style.setProperty('--fk', 100 / 88);
    const win = wins[0], idx = all.indexOf(win), isEd = win.matches('.ed');
    const inner = w => isEd ? w.querySelector('.ed-in') : w.querySelector('code');
    const inn = inner(win);
    if (!inn) { printUnfit(u); return false; }
    inn.classList.add('pblk');
    const n = (isEd ? win.querySelector('.ed-gutter').textContent : inn.textContent).replace(/\n$/, '').split('\n').length;
    const lh = inn.getBoundingClientRect().height / n, extra = win.getBoundingClientRect().height - inn.getBoundingClientRect().height;
    // code wider than its box is scaled down to the box's width (not below 60%)
    const zw = Math.max(0.6, Math.min(1, win.clientWidth / Math.max(1, win.scrollWidth)));
    if (zw < 1) inn.style.zoom = zw;
    const lhz = lh * zw;
    win.classList.add('pclip');
    let L = n;
    const setL = k => (win.style.height = (k * lhz + extra) + 'px');
    setL(L);
    while (over(u) && L > 6) setL(--L);
    if (L >= n || over(u)) { printUnfit(u); return false; }
    const parts = Math.ceil(n / L); L = Math.ceil(n / parts); setL(L);
    const foot = u.querySelector(':scope > .slidefoot > span:last-child');
    const tpl = u.cloneNode(true);
    tpl.querySelectorAll('.ink-layer, .ink-print').forEach(e => e.remove()); tpl.removeAttribute('data-id');
    if (foot) { u.dataset.pfoot = foot.textContent; foot.textContent += ` · code part 1 of ${parts}`; }
    let at = u;
    for (let k = 1; k < parts; k++) {
      const c = tpl.cloneNode(true); c.classList.add('pcode-clone');
      const cw = c.querySelectorAll('.ed, pre.static-code')[idx];
      inner(cw).style.marginTop = (-k * L * lhz / zw) + 'px';
      cw.style.height = (Math.min(L, n - k * L) * lhz + extra) + 'px';
      const f = c.querySelector(':scope > .slidefoot > span:last-child'); if (f && foot) f.textContent = u.dataset.pfoot + ` · code part ${k + 1} of ${parts}`;
      at.after(c); at = c; codeClones.push(c);
    }
    u.dataset.pfit = 'split ' + parts;
    return true;
  }
  // (a second pass, after widgets have settled, leaves slides whose code was already split alone)
  function printFitAll() { document.querySelectorAll('#chap .unit:not(.pcode-clone)').forEach(u => { if (!/^split/.test(u.dataset.pfit || '') && u.dataset.pcfoot === undefined) printFit(u); }); }
  function printUnsplit() { codeClones.splice(0).forEach(c => c.remove()); }
  let printRestore = null;
  async function doPrint(kind) {
    closeMenus();
    printRestore = preparePrint(kind);
    await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
    redrawIn($('chap')); Ink.redrawAll();
    await new Promise(r => setTimeout(r, 120));
    if (kind === 'slides') { printFitAll(); redrawIn($('chap')); Ink.redrawAll(); }
    try { window.print(); } catch (e) { /* blocked */ }
    // On a computer print() waits for the dialog, so the page can be put back soon after. On iPad and iPhone it returns
    // at once and the dialog lays the pages out again when you change the paper or orientation: the print layout
    // stays until the dialog closes (afterprint), or until the next touch on the page.
    const restore = () => { if (printRestore && root.classList.contains('printing')) { printRestore(); printRestore = null; } };
    if (!IOS) setTimeout(restore, 1500);
    else setTimeout(() => document.addEventListener('pointerdown', restore, { once: true, capture: true }), 1000);
  }
  // The browser's own Print (Cmd/Ctrl+P, File > Print): print what is on screen, the slides one per landscape page
  // or the notes as a handout, with the same settings as the Print / Save menu.
  window.addEventListener('beforeprint', () => { if (!printRestore && view === 'lecture' && units.length) printRestore = preparePrint(slides ? 'slides' : 'notes'); });
  window.addEventListener('afterprint', () => { if (printRestore) { const r = printRestore; printRestore = null; r(); } });
  $('pNotes').onclick = () => doPrint('notes');
  if (IOS && $('psIos')) $('psIos').hidden = false;
  // Share: the system share sheet (Messages, Mail, AirDrop, other apps) with a link to this section; where there is
  // none (most desktop browsers), the link is copied.
  function toast(msg) {
    let t = document.querySelector('.toast');
    if (!t) { t = document.createElement('div'); t.className = 'toast'; t.setAttribute('role', 'status'); document.body.appendChild(t); }
    t.textContent = msg; t.hidden = false;
    clearTimeout(toast.t); toast.t = setTimeout(() => (t.hidden = true), 1800);
  }
  async function shareLink() {
    const url = location.href.replace(/^http:\/\/localhost:\d+\//, 'https://sabit-ekin.github.io/entc689-ai/');
    const title = sec ? `${sec.pid} ${sec.title} · ENTC 689` : document.title;
    if (navigator.share) { try { await navigator.share({ title, url }); } catch (e) { /* closed */ } return; }
    try { await navigator.clipboard.writeText(url); toast('Link copied'); } catch (e) { toast('Copy failed: ' + url); }
  }
  $('shareBtn') && ($('shareBtn').onclick = shareLink);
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
            u.querySelectorAll('[data-widget]').forEach(w => { if (!/^(predict|poll|logos)$/.test(w.dataset.widget)) out.sims.push({ sec: s, id: u.dataset.id, title: w.dataset.title || u.dataset.title || 'Interactive' }); });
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
  // Icons page: the course icon library from js/icons-data.js, with a name filter
  async function renderIcons() {
    if (!window.COURSE_ICONS) await loadScript('js/icons-data.js');
    const I = window.COURSE_ICONS; if (!I) { $('iclBody').innerHTML = '<p class="icl-none">The icons could not be loaded.</p>'; return; }
    const ico = (body, ink, soft, kind) => `<span class="icl ${kind}" style="--pc:${ink};--ps:${soft}"><svg viewBox="0 0 24 24" aria-hidden="true">${body}</svg></span>`;
    const pal = c => [`var(--p-${c})`, `var(--p-${c}-soft)`];
    const draw = q => {
      q = (q || '').trim().toLowerCase();
      const hit = label => !q || label.toLowerCase().includes(q);
      let n = 0;
      let html = I.groups.map(([title, color, items]) => {
        const shown = items.filter(it => hit(it[1])); n += shown.length; if (!shown.length) return '';
        return `<section class="icl-grp" style="--pc:var(--p-${color})"><h2>${esc(title)}<small>${shown.length} icons</small></h2><div class="icl-grid">`
          + shown.map(([, label, body, , c2]) => `<div class="icl-tile">${ico(body, ...pal(c2 || color), 'tile')}<b>${esc(label)}</b></div>`).join('') + '</div></section>';
      }).join('');
      const acts = I.activities.filter(a => hit(a[1])); n += acts.length;
      if (acts.length) html += `<section class="icl-grp" style="--pc:var(--maroon-ink)"><h2>Course activities<small>outline icons in each block's own color, beside the block's label</small></h2><div class="icl-grid">`
        + acts.map(([, label, [ink, soft], body]) => `<div class="icl-tile">${ico(body, ink, soft, 'line')}<b>${esc(label)}</b></div>`).join('') + '</div></section>';
      if (!q) {
        const find = k => { for (const [, color, items] of I.groups) for (const it of items) if (it[0] === k) return [it, it[4] || color]; return null; };
        html += `<section class="icl-grp" style="--pc:var(--p-slate)"><h2>Inside colored cards<small>the same drawings as outlines, so a card does not get a box inside a box</small></h2><div class="icl-cards">`
          + [['sup', 'Learn from examples with answers.'], ['unsup', 'Find structure without answers.'], ['rl', 'Learn from rewards by acting.'], ['neuron', 'Weighted sum, then an activation.'], ['llm', 'Predicts the next token.'], ['priv', 'Keep personal data out of prompts.']]
            .map(([k, t]) => { const r = find(k); if (!r) return ''; const [it, c] = r, [ink, soft] = pal(c); return `<div class="icl-card" style="--pc:${ink};--ps:${soft}">${ico(it[2], ink, soft, 'line')}<div><b>${esc(it[1])}</b><span>${esc(t)}</span></div></div>`; }).join('')
          + '</div></section>';
      }
      $('iclBody').innerHTML = html || '<p class="icl-none">No icon matches that name.</p>';
      $('iclCount').textContent = q ? `${n} found` : `${n} icons`;
    };
    const box = $('iclFind'); box.oninput = () => draw(box.value); draw(box.value);
  }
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
  // Part review (#review-N): practice questions drawn from every ready section of part N, mixed across sections
  // (interleaved practice; instructor, Dec 2026: option 1C on top of 1A). "New set" draws again. Nothing is stored but ticks.
  async function renderReview(n) {
    const part = PLAN.parts[n - 1], box = $('revBody');
    if (!part) { box.innerHTML = '<p class="sub">There is no such part.</p>'; return; }
    $('revTitle').textContent = 'Mixed review · ' + part.title;
    Feedback.attachPage(document.querySelector('#v-review .page'), { id: 'page:review-' + n, title: 'Mixed review · ' + part.title });
    const secs = part.chapters.map(k => chByN(k)).filter(Boolean).flatMap(c => c.readySecs || []);
    box.innerHTML = '<p class="sub">Collecting questions…</p>';
    const pool = [];
    await Promise.all(secs.map(s => fetchSection(s).then(html => {
      const t = document.createElement('template'); t.innerHTML = html;
      t.content.querySelectorAll('.practice > .pq').forEach((q, k) => { const it = Practice.parse(q); it.src = `${s.pid} ${s.short || s.title}`; it.order = [s.ch.n, s.n, k]; pool.push(it); });
    }).catch(() => {})));
    if (!pool.length) { box.innerHTML = `<p class="sub">No section in this part has practice questions yet.</p>`; return; }
    const nSec = new Set(pool.map(it => it.src)).size;
    const draw = () => {
      const seed = Date.now() % 1e6, pick = Practice.shuffle(pool, seed).slice(0, Math.min(10, pool.length));
      box.innerHTML = `<p class="sub">${pick.length} questions drawn at random from ${pool.length} in ${nSec} section${nSec === 1 ? '' : 's'}. Each card says where it comes from. <button type="button" class="btn" id="revNew">New set</button></p><div class="practice rv-stack"></div>`;
      Practice.build(box.querySelector('.rv-stack'), pick, { title: 'Mixed review · ' + part.title, key: 'review-' + n, onFinish: () => Progress.mark('review', String(n)) });
      $('revNew').onclick = draw;
      Practice.typeset(box);
    };
    draw();
  }

  // Resources page: links for learning more, from js/resources-data.js (loaded on first visit), grouped by topic,
  // with a word filter and type chips. A group's "sec" (a section slug) becomes a "Chapter N" link at run time.
  async function renderResources() {
    const box = $('resBody');
    if (box.dataset.built) return;
    if (!window.COURSE_RESOURCES) await loadScript('js/resources-data.js');
    const R = window.COURSE_RESOURCES;
    if (!R) { box.innerHTML = '<p class="sub">The resources could not be loaded.</p>'; return; }
    const T = R.types, pal = c => `--pc:var(--p-${c});--ps:var(--p-${c}-soft)`;
    const secBySlug = slug => { for (const c of CHAPTERS) for (const s of c.sections || []) if (s.slug === slug) return s; return null; };
    const counts = {};
    R.groups.forEach(g => g.items.forEach(it => { if (Array.isArray(it)) counts[it[0]] = (counts[it[0]] || 0) + 1; }));
    const total = Object.values(counts).reduce((a, b) => a + b, 0);
    const words = t => t.toLowerCase().normalize('NFD').replace(/[\u0300-\u036f]/g, '').replace(/[^a-z0-9]+/g, ' ');   // filter words match word starts
    const hay = it => ' ' + words([T[it[0]] ? T[it[0]][0] : '', it[1], it[2], it[4]].join(' '));
    const item = (it, logos) => {
      const [type, title, by, url, note, logo] = it, t = T[type] || [type, 'slate'];
      const attrs = `href="${esc(url)}" target="_blank" rel="noopener" data-type="${esc(type)}" data-hay="${esc(hay(it))}"`;
      if (logos) return `<a ${attrs} data-logo="${esc(logo)}"><b>${esc(title)}</b><span>${esc(note)}</span></a>`;
      return `<a class="rs-item" ${attrs}><span class="rs-type" style="${pal(t[1])}">${esc(t[0])}</span><b>${esc(title)}</b>${by ? `<span class="rs-by">${esc(by)}</span>` : ''}<span class="rs-note">${esc(note)}</span></a>`;
    };
    const blocks = g => {   // a subheading starts a new block; each block is one list or logo grid
      const out = []; let cur = { h: '', items: [] };
      g.items.forEach(it => { if (typeof it === 'string') { if (cur.items.length) out.push(cur); cur = { h: it, items: [] }; } else cur.items.push(it); });
      if (cur.items.length) out.push(cur);
      return out.map(b => `<div class="rs-blk">${b.h ? `<h3 class="rs-sub">${esc(b.h)}</h3>` : ''}<div class="${g.logos ? 'logo-grid' : 'rs-list'}">${b.items.map(it => item(it, g.logos)).join('')}</div></div>`).join('');
    };
    const chLink = g => {
      const s = g.sec && secBySlug(g.sec); if (!s) return '';
      return `<a class="rs-ch" href="${s.ready ? secHash(s) : '#lecture-' + s.ch.n}">Chapter ${s.ch.n} · ${esc(s.ch.title)}</a>`;
    };
    box.innerHTML = `<div class="rs-bar">
        <input type="search" id="resFind" placeholder="Filter by word, e.g. attention or LoRA" aria-label="Filter resources by word" autocomplete="off">
        <div class="rs-chips" role="group" aria-label="Show only one type"><button type="button" class="rs-chip" aria-pressed="true" data-t="">All <small>${total}</small></button>${Object.keys(T).filter(k => counts[k]).map(k => `<button type="button" class="rs-chip" aria-pressed="false" data-t="${k}" style="${pal(T[k][1])}">${esc(T[k][0])} <small>${counts[k]}</small></button>`).join('')}</div>
        <span class="rs-count" id="resCount" aria-live="polite"></span>
      </div>
      <nav class="rs-toc" aria-label="Topics">${R.groups.map(g => `<button type="button" data-go="rs-${g.id}" style="${pal(g.color)}">${esc(g.title)}</button>`).join('')}</nav>
      ${R.groups.map(g => `<section class="rs-grp" id="rs-${g.id}" style="${pal(g.color)}"><div class="rs-head"><h2>${esc(g.title)}</h2>${chLink(g)}</div><p class="rs-blurb">${esc(g.blurb)}</p>${blocks(g)}</section>`).join('')}
      <p class="rs-none" id="resNone" hidden>Nothing matches that filter.</p>`;
    box.querySelectorAll('.logo-grid').forEach(el => window.Widgets && window.Widgets.logos && window.Widgets.logos(el));
    let type = '';
    const apply = () => {
      const q = words($('resFind').value).split(' ').filter(Boolean);
      let n = 0;
      box.querySelectorAll('.rs-grp').forEach(g => {
        let gn = 0;
        g.querySelectorAll('.rs-blk').forEach(b => {
          let bn = 0;
          b.querySelectorAll('a[data-type]').forEach(a => { const ok = (!type || a.dataset.type === type) && q.every(w => a.dataset.hay.includes(' ' + w)); a.hidden = !ok; if (ok) bn++; });
          b.hidden = !bn; gn += bn;
        });
        g.hidden = !gn; n += gn;
        const tb = box.querySelector(`.rs-toc [data-go="${g.id}"]`); if (tb) tb.hidden = !gn;
      });
      $('resCount').textContent = n === total ? '' : `${n} of ${total} shown`;
      $('resNone').hidden = n > 0;
    };
    $('resFind').oninput = apply;
    box.querySelectorAll('.rs-chip').forEach(b => b.onclick = () => {
      type = b.dataset.t;
      box.querySelectorAll('.rs-chip').forEach(x => x.setAttribute('aria-pressed', String(x === b)));
      apply();
    });
    box.querySelectorAll('.rs-toc [data-go]').forEach(b => b.onclick = () => { const t = $(b.dataset.go); if (t) t.scrollIntoView({ behavior: GD.reducedMotion() ? 'auto' : 'smooth', block: 'start' }); });
    box.dataset.built = '1';
    apply();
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

  /* ===== playgrounds: the gallery (#playgrounds) and one lab per page (#play-slug?settings) ===== */
  // js/play/catalog.js lists the labs; a lab is js/play/pgmath.js + core.js (shared) + <slug>-algo.js + <slug>.js
  const loadPlayCatalog = () => loadScript('js/play/catalog.js');
  let pgTopic = 'all', pgQuery = '';
  async function renderPlaygrounds() {
    await loadPlayCatalog();
    const CAT = window.PG_CATALOG || [], TOP = window.PG_TOPICS || [], topicName = Object.fromEntries(TOP);
    const used = TOP.filter(([k]) => CAT.some(c => c.topic === k));
    const fb = $('pgFilter');
    if (!fb.dataset.built) {
      fb.dataset.built = '1';
      fb.innerHTML = `<button type="button" data-t="all">All</button>${used.map(([k, t]) => `<button type="button" data-t="${esc(k)}">${esc(t)}</button>`).join('')}<input type="search" id="pgSearch" placeholder="Find a method, e.g. Adam or DBSCAN" aria-label="Find a playground by method">`;
      fb.querySelectorAll('button').forEach(b => (b.onclick = () => { pgTopic = b.dataset.t; paint(); }));
      $('pgSearch').oninput = e => { pgQuery = e.target.value.trim().toLowerCase(); paint(); };
    }
    function paint() {
      fb.querySelectorAll('button').forEach(b => b.setAttribute('aria-pressed', b.dataset.t === pgTopic));
      const list = CAT.filter(c => (pgTopic === 'all' || c.topic === pgTopic) && (!pgQuery || (c.title + ' ' + c.blurb + ' ' + c.methods.join(' ')).toLowerCase().includes(pgQuery)));
      list.sort((a, b) => (b.ready ? 1 : 0) - (a.ready ? 1 : 0));
      $('pgGrid').innerHTML = list.map(c => {
        const ms = c.methods.slice(0, 6).map(x => `<span>${esc(x)}</span>`).join('') + (c.methods.length > 6 ? `<span>+${c.methods.length - 6} more</span>` : '');
        const inner = `<div class="pg-th">${c.thumb || ''}</div><div class="pg-cb"><span class="pg-tp">${esc(topicName[c.topic] || '')}</span><h2>${esc(c.title)}</h2><p>${esc(c.tagline || c.blurb)}</p><div class="pg-ms">${ms}</div><span class="pg-go">${c.ready ? 'Open the lab →' : 'Coming soon'}</span></div>`;
        return c.ready ? `<a class="pg-card" href="#play-${esc(c.slug)}">${inner}</a>` : `<div class="pg-card soon" aria-disabled="true">${inner}</div>`;
      }).join('') || '<p class="pg-empty">No playground matches. Try another word.</p>';
    }
    paint();
  }
  let playInst = null, playSlug = null, playToken = 0, playSaveT = 0;
  const baseTitle = document.title;
  function closePlay() {
    if (playInst) { try { playInst.destroy && playInst.destroy(); } catch (e) { console.error(e); } }
    playInst = null; playSlug = null; playToken++;
    if (document.title !== baseTitle && /Playgrounds/.test(document.title)) document.title = baseTitle;
    const mnt = $('pgMount'); if (mnt) mnt.innerHTML = '';
  }
  async function renderPlay(slug, query) {
    if (playSlug === slug && playInst) return;   // only the settings in the link changed (written by the lab itself)
    closePlay();
    const tok = playToken;
    await loadPlayCatalog();
    const c = (window.PG_CATALOG || []).find(x => x.slug === slug);
    if (!c || !c.ready) { location.hash = '#playgrounds'; return; }   // a coming-soon lab has no page yet
    playSlug = slug;
    document.title = `${c.title} · Playgrounds · ENTC 689`;
    $('pgCrumb').textContent = c.title; $('pgTitle').textContent = c.title; $('pgBlurb').textContent = c.blurb;
    Feedback.attachPage(document.querySelector('#v-play .pg-hacts'), { id: 'pg:' + slug, title: c.title + ' · Playgrounds' }, 'append');
    const notes = (c.notes || []).map(pid => READY.find(s => s.pid === pid)).filter(Boolean);
    $('pgChips').innerHTML = c.methods.map(m => `<span>${esc(m)}</span>`).join('') + notes.map(s => `<a href="${secHash(s)}" title="${esc(s.title)}">In the notes: ${esc(s.pid)} ${esc(s.short || s.title)}</a>`).join('');
    $('pgAbout').innerHTML = '';
    const mnt = $('pgMount');
    // a full-page lab has no blue "Interactive" frame (instructor, Dec 2026): the page is the lab, so it fits the window
    mnt.innerHTML = `<div class="pg-body" role="region" aria-label="Playground · ${esc(c.title)}"><p class="pg-note" style="padding:1em">Loading the lab…</p></div>`;
    // scripts: other files a lab builds on, such as a section's widget file whose math it reuses (pinn: js/widgets-ch09b.js)
    for (const f of [...(c.scripts || []), 'js/play/pgmath.js', 'js/play/core.js', ...(c.uses || []).flatMap(u => [`js/play/${u}-algo.js`, `js/play/${u}.js`]), `js/play/${slug}-algo.js`, `js/play/${slug}.js`]) await loadScript(f);   // uses: shared extras such as 'data' (Your data)
    if (tok !== playToken) return;   // left the page while loading
    const body = mnt.querySelector('.pg-body');
    if (!window.PG || !PG.has(slug)) { body.innerHTML = '<div class="soon-note">This playground could not load.</div>'; return; }
    const params = Object.fromEntries(new URLSearchParams(query));
    const api = {
      slug, params,
      save(obj) {
        // coalesced: browsers limit how often the address may change (Safari ~100 per 30 s), and sliders call this on every input
        const q = new URLSearchParams(Object.entries(obj).filter(([, v]) => v !== undefined && v !== null && v !== '').map(([k, v]) => [k, String(v)])).toString();
        clearTimeout(playSaveT);
        playSaveT = setTimeout(() => { if (tok === playToken && location.hash.startsWith(`#play-${slug}`)) history.replaceState(null, '', `#play-${slug}${q ? '?' + q : ''}`); }, 250);
      },
      about(html) { $('pgAbout').innerHTML = html; const mj = window.MathJax; if (mj && mj.startup && mj.startup.promise) mj.startup.promise.then(() => mj.typesetPromise([$('pgAbout')])).catch(() => {}); },
      // share(label, tip): rename the Copy link button when the link leaves something out (a typed prompt stays local)
      share(label, tip) { const b = $('pgShare'); if (!b || tok !== playToken) return; b.dataset.label = label || ''; b.textContent = label || 'Copy link'; b.title = tip || ''; }
    };
    api.share(null);
    body.innerHTML = '';
    try { playInst = PG.mount(slug, body, api) || {}; } catch (e) { console.error(e); body.innerHTML = '<div class="soon-note">This playground failed to start.</div>'; }
  }
  $('pgShare') && ($('pgShare').onclick = () => {
    const b = $('pgShare'), done = t => { b.textContent = t; setTimeout(() => (b.textContent = b.dataset.label || 'Copy link'), 1600); };
    if (navigator.clipboard) navigator.clipboard.writeText(location.href).then(() => done('Link copied'), () => done('Copy failed')); else done('Copy failed');
  });

  async function renderLab() {
    const idx = await buildIndex();
    $('labList').innerHTML = byChapter(idx.sims, mine => '<div class="simlist">' + mine.map((x, i) => `<a href="${secHash(x.sec)}" data-sec="${esc(x.sec.pid)}" data-u="${esc(x.id)}"><b>${esc(x.title)}</b><span>${esc(x.sec.pid)} ${esc(x.sec.title)}</span></a>`).join('') + '</div>') || '<p class="sub">No interactives yet.</p>';
    $('labList').querySelectorAll('a[data-u]').forEach(a => (a.onclick = e => { e.preventDefault(); jumpTo(READY.find(s => s.pid === a.dataset.sec), a.dataset.u); }));
  }

  /* ===== home ===== */
  function renderHome() {
    syncNavCh();
    // the AI landscape map from 1.1 (instructor, Dec 2026): its chapter-1 script is loaded only when home opens
    const mapBox = $('homeMap'), mapEl = mapBox && mapBox.querySelector('[data-widget]');
    if (mapEl && !instances.has(mapEl)) loadScript('js/widgets-ch01d.js').then(() => initWidgets(mapBox));
    // schedule grouped by part, in the part colors of the sidebar. Materials = what is published; this reader's progress is in the right column.
    const PCOL = ['--p-teal', '--p-blue', '--p-purple', '--p-orange', '--p-gold'];
    const partRow = (p, pi) => `<tr class="part" style="--pc:var(${PCOL[pi % PCOL.length]})"><th colspan="2" scope="rowgroup">${esc(p.title)}</th></tr>`;
    const schedRow = (x, pi) => {
      const nr = x.readySecs.length, total = (x.sections || []).length;
      const chips = nr ? `<span class="chip">${nr < total ? nr + ' of ' + total : nr} section${total === 1 ? '' : 's'}</span><span class="chip">slides</span><span class="chip m">Python</span>${x.review ? '<span class="chip">self-paced review</span>' : x.selfStudy ? '<span class="chip">self-study</span>' : ''}` : '<span class="chip soon">Coming soon</span>';
      return `<tr style="--pc:var(${PCOL[pi % PCOL.length]})"${nr ? '' : ' class="soon"'}><td class="tt">${x.n ? `<span class="cn">${x.n}</span>` : ''}${nr ? `<a href="#lecture-${x.n}">${esc(x.title)}</a>` : esc(x.title)}${x.topics ? `<div class="topics">${esc(x.topics)}</div>` : ''}</td><td class="mat"><div class="chips">${chips}</div></td></tr>`;
    };
    $('schedBody').innerHTML = PLAN.parts.map((p, pi) => partRow(p, pi) + p.chapters.map(k => chByN(k)).filter(Boolean).map(x => schedRow(x, pi)).join('')).join('');
    renderProgCard(PCOL);
  }
  // The "Your progress" card in the home page's right column: a switch, then (while on) the course total and every
  // chapter's sections read, grouped by part. Off: one line saying so, and the switch to turn it back on.
  function renderProgCard(PCOL) {
    const card = $('progCard'), sw = $('progSw'), box = $('progBox');
    sw.setAttribute('aria-checked', String(progOn));
    sw.onclick = () => Progress.set(!progOn);
    card.classList.toggle('off', !progOn);
    if (!progOn) { box.innerHTML = '<p class="pc-off">Progress is off in this browser: nothing is recorded or shown. Turn it on to keep track of the sections you have read and the exercises you have passed.</p>'; return; }
    const nRead = READY.filter(s => Progress.has('read', s.pid)).length, nEx = Progress.count('ex');
    const pct = READY.length ? Math.round(100 * nRead / READY.length) : 0;
    const rows = PLAN.parts.map((p, pi) => {
      const chs = p.chapters.map(k => chByN(k)).filter(x => x && x.readySecs.length);
      if (!chs.length) return '';
      return `<div class="pc-part" style="--pc:var(${PCOL[pi % PCOL.length]})"><div class="pc-ph">${esc(p.title)}</div>` + chs.map(x => {
        const nr = x.readySecs.length, nd = x.readySecs.filter(s => Progress.has('read', s.pid)).length, cp = Math.round(100 * nd / nr);
        const st = nd === nr ? '<b class="pc-done">✓ Done</b>' : `${nd}/${nr}`;
        return `<a class="pc-ch${nd === nr ? ' done' : ''}" href="#lecture-${x.n}" title="${esc(x.title)}: ${nd} of ${nr} sections read"><span class="cn">${x.n}</span><span class="pc-t">${esc(x.title)}</span><span class="pc-n">${st}</span><span class="pc-b"><i style="width:${cp}%"></i></span></a>`;
      }).join('') + '</div>';
    }).join('');
    box.innerHTML = `<p class="pc-sum">${nRead} of ${READY.length} sections read · ${nEx} exercise${nEx === 1 ? '' : 's'} passed</p><div class="prog" role="progressbar" aria-label="Sections read" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${pct}"><i style="width:${pct}%"></i></div><div class="pc-list">${rows}</div><p class="pc-note">Saved in this browser.</p>`;
  }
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
  // the notes pill's own buttons after the pen tools
  $('dTheme').onclick = () => toggleTheme();
  $('dSlides').onclick = () => $('mSlides').click();
  $('dTop').onclick = () => {
    const y0 = scrollY;
    window.scrollTo({ top: 0, behavior: GD.reducedMotion() ? 'auto' : 'smooth' });
    setTimeout(() => { if (scrollY && scrollY >= y0 - 2) window.scrollTo(0, 0); }, 500);   // where smooth scrolling does not run
  };

  /* ===== slide control pill (K2) ===== */
  const pill = $('sPill'), pmenu = $('pMenu');
  function syncPill() {
    const pill = $('sPill'), pmenu = $('pMenu');
    if (!pill || !pmenu) return;
    const t = Ink.tool, q = k => pill.querySelector(`[data-p="${k}"]`);
    q('pen').setAttribute('aria-pressed', String(t === 'pen')); q('hl').setAttribute('aria-pressed', String(t === 'hl')); q('er').setAttribute('aria-pressed', String(t === 'eraser'));
    pill.querySelectorAll('[data-c]').forEach(b => b.setAttribute('aria-pressed', String(t === 'pen' && b.dataset.c === Ink.color)));
    q('undo').disabled = !Ink.canUndo();
    if (q('bar')) q('bar').setAttribute('aria-pressed', String(document.querySelector('.lecbar').classList.contains('peek')));
    const st = pmenu.querySelector('[data-m="steps"]');
    if (st) { st.setAttribute('aria-pressed', String(stepReveal)); st.textContent = 'Reveal step by step: ' + (stepReveal ? 'on' : 'off'); }
    q('notes').setAttribute('aria-pressed', $('sNotes').getAttribute('aria-pressed'));
    q('prev').disabled = cur === 0 && !nextSec(-1); q('next').disabled = cur >= units.length - 1 && !frags(units[cur] || document.body).some(f => !f.classList.contains('shown')) && !nextSec(1);
    pill.classList.toggle('pinned', !!t || !pmenu.hidden || pill.classList.contains('dragging'));
    const onWb = !!(units[cur] && units[cur].classList.contains('wb')), nWb = units.filter(u => u.classList.contains('wb')).length;
    pmenu.querySelector('[data-m="wbdel"]').hidden = !onWb; q('wbdel').hidden = !onWb;
    const all = pmenu.querySelector('[data-m="wbdelall"]'); all.hidden = !nWb;
    if (!all.classList.contains('armed')) all.textContent = nWb > 1 ? `Delete all ${nWb} added blank pages` : 'Delete the added blank page';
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
    wb: () => addWhiteboard(), wbdel: () => confirmClick(q2('wbdel'), Ink.count([units[cur]]) > 0, '', removeWhiteboard), hl: () => $('tHl').click(), er: () => $('tEr').click(), undo: () => Ink.undo(), clr: () => $('tClear').click(), full: () => $('sFull').click(), theme: () => toggleTheme(), notesview: () => { location.hash = $('mNotes').getAttribute('href'); },
    more: () => { pmenu.hidden = !pmenu.hidden; pill.querySelector('[data-p="more"]').setAttribute('aria-expanded', String(!pmenu.hidden)); },
    // the slide's own question thread (the same one as its "Ask or comment" button in the notes); an added blank page uses the slide before it
    bar: () => { const b = document.querySelector('.lecbar'); const on = !b.classList.contains('peek'); b.classList.toggle('peek', on); b.classList.toggle('pin', on); if (!on) closeMenus(); },
    ask: () => { let i = cur; while (i > 0 && units[i].classList.contains('wb')) i--; Feedback.open(units[i]); } };
  const q2 = k => pill.querySelector(`[data-p="${k}"]`);
  pill.querySelectorAll('[data-p]').forEach(b => b.addEventListener('click', e => { e.stopPropagation(); hidePillTip(); pact[b.dataset.p](); syncPill(); }));
  // Hover (or keyboard focus) on a pill control shows its name in a label beside the pill, instead of the browser's slow tooltip.
  // The title moves to data-t while the label shows, and comes back after (the theme button rewrites its title, so read it fresh each time).
  const ptip = document.createElement('span'); ptip.className = 'ptip'; ptip.hidden = true; ptip.setAttribute('aria-hidden', 'true'); pill.appendChild(ptip);
  let tipEl = null;
  function hidePillTip() { ptip.hidden = true; if (tipEl && !tipEl.title && tipEl.dataset.t) tipEl.title = tipEl.dataset.t; tipEl = null; }
  function showPillTip(el) {
    if (tipEl === el) return;
    hidePillTip();
    const t = el.title || el.getAttribute('aria-label'); if (!t || pill.classList.contains('dragging') || !pmenu.hidden) return;
    tipEl = el; if (el.title) { el.dataset.t = el.title; el.title = ''; }
    ptip.textContent = t; ptip.hidden = false;
    const pr = pill.getBoundingClientRect(), r = el.getBoundingClientRect(), w = ptip.offsetWidth, h = ptip.offsetHeight, gap = 10;
    const d = ['dock-t', 'dock-l', 'dock-r'].find(c => pill.classList.contains(c)) || 'dock-b';
    let x, y;
    if (d === 'dock-b' || d === 'dock-t') {
      x = r.left + r.width / 2 - w / 2; x = Math.max(6, Math.min(innerWidth - w - 6, x)) - pr.left;
      y = d === 'dock-b' ? -h - gap : pr.height + gap;
    } else {
      y = r.top + r.height / 2 - h / 2 - pr.top;
      x = d === 'dock-l' ? pr.width + gap : -w - gap;
    }
    ptip.style.left = x + 'px'; ptip.style.top = y + 'px';
  }
  const tipTarget = e => e.target.closest && e.target.closest('#sPill > button, #sPill .pinks > button, #sPill > .pn, #sPill > .pgrip');
  pill.addEventListener('pointerover', e => { if (e.pointerType === 'touch') return; const el = tipTarget(e); if (el) showPillTip(el); });
  pill.addEventListener('pointerout', e => { const el = tipTarget(e); if (el && el === tipEl && !el.contains(e.relatedTarget)) hidePillTip(); });
  pill.addEventListener('focusin', e => { const el = tipTarget(e); if (el && el.matches(':focus-visible')) showPillTip(el); });
  pill.addEventListener('focusout', hidePillTip);
  pill.addEventListener('pointerdown', hidePillTip);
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
  const mact = { presenter: () => $('sPresenter').click(), blank: () => tool('blank'), white: () => tool('white'), spot: () => tool('spot'), timer: () => tool('t2'),
    print: () => { document.querySelector('.lecbar').classList.add('peek'); $('psBtn').click(); }, share: () => shareLink(), steps: () => setStepReveal(!stepReveal) };
  const mconfirm = {
    wbdel: b => confirmClick(b, Ink.count([units[cur]]) > 0, 'Click again: delete page and drawing', removeWhiteboard),
    wbdelall: b => { const w = units.filter(u => u.classList.contains('wb')); return confirmClick(b, true, `Click again: delete ${w.length === 1 ? 'it' : 'all ' + w.length}${Ink.count(w) ? ' and the drawings' : ''}`, removeAllWhiteboards); }
  };
  pmenu.querySelectorAll('[data-m]').forEach(b => b.addEventListener('click', e => {
    e.stopPropagation();
    if (mconfirm[b.dataset.m]) { if (mconfirm[b.dataset.m](b)) pmenu.hidden = true; syncPill(); return; }
    pmenu.hidden = true; mact[b.dataset.m](); syncPill();
  }));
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
      if (k === 'd' || k === 'D') return toggleTheme();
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

  /* ===== light / dark switch: the choice is kept in this browser; landing back on the system's theme clears it, so the page follows the system again ===== */
  const TKEY = 'entc689-theme', sysDark = matchMedia('(prefers-color-scheme: dark)');
  const isDark = () => (document.documentElement.dataset.theme || (sysDark.matches ? 'dark' : 'light')) === 'dark';
  function syncTheme() {
    const d = isDark(), next = d ? 'light' : 'dark', lbl = `Switch to ${next} theme`;
    document.documentElement.classList.toggle('is-dark', d);
    const b = $('themeBtn'); if (b) { b.setAttribute('aria-label', lbl); b.title = lbl; }
    const pt = document.querySelector('#sPill [data-p="theme"]'); if (pt) { pt.setAttribute('aria-label', lbl); pt.title = `${lbl} (D)`; }
  }
  function toggleTheme() {
    const next = isDark() ? 'light' : 'dark', follow = next === (sysDark.matches ? 'dark' : 'light');
    if (follow) delete document.documentElement.dataset.theme; else document.documentElement.dataset.theme = next;
    try { if (follow) localStorage.removeItem(TKEY); else localStorage.setItem(TKEY, next); } catch (e) { /* storage unavailable */ }
    syncTheme();
  }
  $('themeBtn').addEventListener('click', toggleTheme);
  // menu button: below 1200 px (where the eight course links no longer fit in one row) they fold into a Menu button
  const appbar = document.querySelector('.appbar'), navBtn = $('navBtn');
  const setNav = open => { appbar.classList.toggle('nav-open', open); navBtn.setAttribute('aria-expanded', String(open)); };
  navBtn.addEventListener('click', e => { e.stopPropagation(); setNav(!appbar.classList.contains('nav-open')); });
  appbar.querySelector('nav').addEventListener('click', e => { if (e.target.closest('a')) setNav(false); });
  document.addEventListener('click', e => { if (!appbar.contains(e.target)) setNav(false); });
  document.addEventListener('keydown', e => { if (e.key === 'Escape' && appbar.classList.contains('nav-open')) { setNav(false); navBtn.focus(); } });
  sysDark.addEventListener ? sysDark.addEventListener('change', syncTheme) : sysDark.addListener(syncTheme);
  syncTheme();
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(() => { if (slides) sizeStage(); redrawIn(document.body); });

  // Hooks for the automated audit (tools/audit.js): no effect on normal use.
  window.CourseDebug = { plan: PLAN, ready: READY, units: () => units, show, slidesOn: () => slides, instances };
  route();
})();
