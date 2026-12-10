/* Questions & comments, attached to lecture sections.
   Storage:
   - On the Claude-hosted page: the shared database.
       feedback/<viewerId>   { items: [ {id, lec, unit, unitTitle, kind, text, anon, ts} ] }
       answers/<viewerId>__<itemId>   { text, resolved, ts }   (instructor only)
     Rules: everyone with access reads; each student writes only their own doc;
     the instructor (and Editors) can moderate and answer.
   - Anywhere else: this browser only, with a clear note. */
(function () {
  'use strict';
  const KINDS = { question: 'Question', confusing: 'Something is confusing', typo: 'Typo or error', idea: 'Suggestion' };
  const LS = 'course-feedback-local-v1';
  /* Public site: questions and answers live in GitHub Discussions through giscus (instructor, Dec 2026).
     One discussion per lecture unit or page, titled with its id (mapping "specific", strict). The giscus
     script loads only when a student opens the panel. Off while categoryId is empty: the panel then
     falls back to "this browser only". privateUrl: an optional private form for students who prefer not
     to post publicly. On claude.ai the shared store below is used instead. */
  const GISCUS = { repo: 'sabit-ekin/ml-to-genai', repoId: 'R_kgDOV-5wfA', category: 'Q&A', categoryId: 'DIC_kwDOV-5wfM4DM53t', privateUrl: '' };
  const DISCUSSIONS = 'https://github.com/' + GISCUS.repo + '/discussions';
  const useGiscus = () => S.mode === 'local' && !!GISCUS.categoryId;
  const S = {
    mode: 'local', db: null, user: null, me: null, owner: false, canWrite: false,
    docs: {},           // uid -> items[]
    answers: {},        // key -> {text, resolved, ts}
    names: {},
    listeners: [], panelUnit: null, lecture: null, loaded: false
  };
  const esc = s => String(s == null ? '' : s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const when = ts => { const d = new Date(ts); return isNaN(d) ? '' : d.toLocaleString([], { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' }); };
  const emit = () => S.listeners.forEach(f => { try { f(); } catch (e) { /* ignore */ } });

  /* ---------- storage ---------- */
  function loadLocal() {
    try { const d = JSON.parse(localStorage.getItem(LS) || '{}'); S.docs = { me: d.items || [] }; S.answers = d.answers || {}; } catch (e) { S.docs = { me: [] }; }
    S.me = 'me'; S.canWrite = true; S.owner = true; S.loaded = true;
  }
  function saveLocal() { try { localStorage.setItem(LS, JSON.stringify({ items: S.docs.me || [], answers: S.answers })); } catch (e) { /* ignore */ } }

  async function connect() {
    loadLocal(); emit();
    if (!window.claude || !window.claude.use) return;
    let db = null, user = null;
    try { [db, user] = await Promise.all([window.claude.use('db'), window.claude.use('user')]); } catch (e) { return; }
    if (!db || !user) return;
    const me = await user.id();
    S.mode = 'shared'; S.db = db; S.user = user; S.me = me; S.docs = {}; S.answers = {}; S.loaded = false;
    S.owner = !!(await user.canEdit());
    const cw = await user.can('data.write');
    S.canWrite = !!me && cw !== false;
    emit();
    const timer = setTimeout(() => { S.slow = true; emit(); }, 10000);
    db.collection('feedback').onSnapshot(snap => {
      const docs = {};
      snap.docs.forEach(d => { const b = d.data() || {}; docs[d.id] = Array.isArray(b.items) ? b.items : []; });
      S.docs = docs; S.loaded = true;
      if (!snap.metadata.fromCache) { clearTimeout(timer); S.slow = false; }
      resolveNames(); emit();
    }, () => { clearTimeout(timer); S.error = true; emit(); });
    db.collection('answers').onSnapshot(snap => {
      const a = {};
      snap.docs.forEach(d => { a[d.id] = d.data() || {}; });
      S.answers = a; emit();
    }, () => { /* answers optional */ });
  }
  async function resolveNames() {
    if (!S.user) return;
    const ids = Object.keys(S.docs).filter(id => !(id in S.names));
    if (!ids.length) return;
    try { const ps = await S.user.profiles(ids); ids.forEach(id => { S.names[id] = (ps[id] && ps[id].name) || ''; }); emit(); } catch (e) { /* names optional */ }
  }

  let writing = Promise.resolve();
  function writeMine(items) {
    if (S.mode === 'local') { S.docs.me = items; saveLocal(); emit(); return Promise.resolve(); }
    S.docs[S.me] = items; emit();
    writing = writing.then(() => S.db.doc('feedback/' + S.me).set({ items })).catch(e => { S.writeError = true; emit(); throw e; });
    return writing;
  }
  function writeAnswer(key, data) {
    S.answers[key] = Object.assign({}, S.answers[key], data); emit();
    if (S.mode === 'local') { saveLocal(); return Promise.resolve(); }
    return S.db.doc('answers/' + key).set(S.answers[key]);
  }

  /* ---------- queries ---------- */
  function all() {
    const out = [];
    Object.entries(S.docs).forEach(([uid, items]) => items.forEach(it => out.push(Object.assign({ uid, key: uid + '__' + it.id }, it))));
    return out.sort((a, b) => b.ts - a.ts);
  }
  const forUnit = u => all().filter(x => x.unit === u);
  const forLecture = n => all().filter(x => x.lec === n);
  function author(x) {
    const mine = x.uid === S.me;
    if (S.mode === 'local') return 'You (this browser)';
    if (x.anon && !S.owner) return mine ? 'You (anonymous to classmates)' : 'Anonymous classmate';
    const n = S.names[x.uid] || 'A student';
    return (mine ? 'You' : n) + (x.anon && S.owner ? ' · asked anonymously' : '');
  }

  /* ---------- panel ---------- */
  let panel = null;
  function ensurePanel() {
    if (panel) return panel;
    panel = document.createElement('aside');
    panel.className = 'fb-panel'; panel.hidden = true;
    panel.setAttribute('role', 'dialog'); panel.setAttribute('aria-label', 'Questions and comments');
    panel.innerHTML = `
      <div class="fb-head"><div><div class="fb-k">Questions &amp; comments</div><div class="fb-t"></div></div><button class="btn" data-close aria-label="Close">✕</button></div>
      <div class="fb-scope"><label><input type="radio" name="fbscope" value="unit" checked> This section</label><label><input type="radio" name="fbscope" value="lec"> Whole lecture</label></div>
      <div class="fb-note"></div>
      <div class="fb-list" aria-live="polite"></div>
      <div class="fb-gisc giscus" hidden></div>
      <form class="fb-form">
        <label for="fbKind">Type</label>
        <select id="fbKind">${Object.entries(KINDS).map(([k, v]) => `<option value="${k}">${v}</option>`).join('')}</select>
        <label for="fbText">Your question or comment</label>
        <textarea id="fbText" rows="4" maxlength="2000" placeholder="What is unclear, what would help, or what is wrong?"></textarea>
        <label class="fb-anon"><input type="checkbox" id="fbAnon"> Hide my name from classmates</label>
        <div class="fb-anon-note">The instructor can still see who wrote it.</div>
        <div class="fb-row"><button class="btn primary" type="submit">Post</button><span class="fb-status" aria-live="polite"></span></div>
      </form>`;
    document.body.appendChild(panel);
    panel.querySelector('[data-close]').onclick = close;
    panel.querySelectorAll('[name=fbscope]').forEach(r => (r.onchange = renderPanel));
    panel.querySelector('form').addEventListener('submit', async e => {
      e.preventDefault();
      const ta = panel.querySelector('#fbText'), text = ta.value.trim(), st = panel.querySelector('.fb-status');
      if (!text) { st.textContent = 'Write something first.'; return; }
      const u = S.panelUnit;
      const item = { id: Date.now().toString(36) + Math.random().toString(36).slice(2, 6), lec: u.lec || 0, unit: u.id, unitTitle: u.title, kind: panel.querySelector('#fbKind').value, text, anon: panel.querySelector('#fbAnon').checked, ts: Date.now() };
      if (u.page) item.page = true;
      const mine = (S.docs[S.me] || []).slice();
      mine.push(item);
      st.textContent = 'Posting…';
      try { await writeMine(mine); ta.value = ''; st.textContent = S.mode === 'local' ? 'Saved in this browser.' : 'Posted. Thank you!'; }
      catch (err) { st.textContent = 'Could not post. You may have view-only access to this page.'; }
    });
    document.addEventListener('keydown', e => { if (e.key === 'Escape' && !panel.hidden) close(); });
    return panel;
  }
  // A lecture unit, or a page of the site (Resources, a playground lab, a mixed review…): ctx = { id, title, lec, page }
  function open(unitEl) {
    openCtx({ id: unitEl.dataset.id, title: unitEl.dataset.title || '', lec: S.lecture ? S.lecture.n : 0, page: false });
  }
  function openCtx(ctx) {
    ensurePanel();
    S.panelUnit = ctx;
    panel.querySelector('.fb-t').textContent = ctx.page ? ctx.title : (ctx.lec ? 'Chapter ' + ctx.lec + ' · ' : '') + ctx.title;
    panel.querySelector('.fb-scope').hidden = !!ctx.page;
    if (ctx.page) panel.querySelector('[name=fbscope][value=unit]').checked = true;
    panel.hidden = false;
    renderPanel();
    if (!useGiscus()) setTimeout(() => panel.querySelector('#fbText').focus(), 50);
  }

  /* ---------- giscus (GitHub Discussions) ---------- */
  // the course page and the atlas page share one rule: data-theme when the student picked a theme, else the system setting
  const sysDark = window.matchMedia ? matchMedia('(prefers-color-scheme: dark)') : { matches: false };
  const gTheme = () => (document.documentElement.dataset.theme || (sysDark.matches ? 'dark' : 'light')) === 'dark' ? 'dark' : 'light';
  function loadGiscus(term) {
    const box = panel.querySelector('.fb-gisc');
    if (S.gTerm === term && box.querySelector('iframe')) return;
    S.gTerm = term; box.innerHTML = '';
    const s = document.createElement('script');
    s.src = 'https://giscus.app/client.js'; s.async = true; s.crossOrigin = 'anonymous';
    Object.entries({
      repo: GISCUS.repo, 'repo-id': GISCUS.repoId, category: GISCUS.category, 'category-id': GISCUS.categoryId,
      mapping: 'specific', term, strict: '1', 'reactions-enabled': '1', 'emit-metadata': '0',
      'input-position': 'top', theme: gTheme(), lang: 'en'
    }).forEach(([k, v]) => s.setAttribute('data-' + k, v));
    box.appendChild(s);
  }
  // keep the thread in the site's light or dark theme
  const syncTheme = () => {
    const f = panel && panel.querySelector('.fb-gisc iframe');
    if (f) f.contentWindow.postMessage({ giscus: { setConfig: { theme: gTheme() } } }, 'https://giscus.app');
  };
  new MutationObserver(syncTheme).observe(document.documentElement, { attributes: true, attributeFilter: ['class', 'data-theme'] });
  if (sysDark.addEventListener) sysDark.addEventListener('change', syncTheme);
  function renderGiscus() {
    ['.fb-scope', '.fb-list', '.fb-form'].forEach(q => (panel.querySelector(q).hidden = true));
    panel.querySelector('.fb-gisc').hidden = false;
    panel.querySelector('.fb-note').innerHTML = 'Questions and answers are public, in the course\'s <a href="' + DISCUSSIONS + '" target="_blank" rel="noopener">GitHub Discussions</a>. Sign in with GitHub to post; anyone can read.'
      + (GISCUS.privateUrl ? ' <a href="' + esc(GISCUS.privateUrl) + '" target="_blank" rel="noopener">Prefer to ask privately?</a>' : '');
    loadGiscus(S.panelUnit.id);
  }
  function close() { if (panel) panel.hidden = true; }

  function itemHTML(x, withSection) {
    const a = S.answers[x.key] || {};
    const mine = x.uid === S.me;
    return `<div class="fb-item ${a.resolved ? 'resolved' : ''}" data-key="${esc(x.key)}">
      <div class="fb-meta"><span class="chip ${x.kind === 'typo' ? 'due' : x.kind === 'question' ? 'm' : ''}">${esc(KINDS[x.kind] || x.kind)}</span>${a.resolved ? '<span class="chip ok">Resolved</span>' : ''}<span>${esc(author(x))}</span><span>${esc(when(x.ts))}</span></div>
      ${withSection ? `<div class="fb-sec">${x.lec && S.lecture && x.lec !== S.lecture.n ? 'Chapter ' + esc(x.lec) + ' · ' : ''}${esc(x.unitTitle)}</div>` : ''}
      <div class="fb-text"></div>
      ${a.text ? `<div class="fb-ans"><b>Instructor</b><div class="fb-ans-t"></div></div>` : ''}
      ${mine ? '<button class="linkbtn" data-del>Delete</button>' : ''}
    </div>`;
  }
  function fillTexts(root, items) {
    root.querySelectorAll('.fb-item').forEach(el => {
      const x = items.find(i => i.key === el.dataset.key); if (!x) return;
      el.querySelector('.fb-text').textContent = x.text;
      const at = el.querySelector('.fb-ans-t'); if (at) at.textContent = (S.answers[x.key] || {}).text || '';
      const del = el.querySelector('[data-del]');
      if (del) del.onclick = () => { writeMine((S.docs[S.me] || []).filter(i => i.id !== x.id)).catch(() => {}); };
    });
  }
  function noteHTML() {
    if (S.mode === 'local') return 'Saved in this browser only. Questions reach the instructor once the course site is connected to a shared service (see the authoring guide).';
    if (S.error) return 'Comments could not be loaded right now.';
    if (S.slow && !S.loaded) return 'Still connecting to the comment store…';
    if (!S.canWrite) return 'You can read questions here. To post, ask the instructor for Contributor access to this page.';
    return 'Your classmates can read questions too; you may hide your name from them.';
  }
  function renderPanel() {
    if (!panel || panel.hidden || !S.panelUnit) return;
    if (useGiscus()) { renderGiscus(); return; }
    const scope = panel.querySelector('[name=fbscope]:checked').value;
    const items = scope === 'unit' || S.panelUnit.page ? forUnit(S.panelUnit.id) : forLecture(S.panelUnit.lec || 0);
    panel.querySelector('.fb-note').textContent = noteHTML();
    const list = panel.querySelector('.fb-list');
    list.innerHTML = items.length ? items.map(x => itemHTML(x, scope !== 'unit')).join('') : '<div class="fb-empty">No questions here yet. Be the first to ask.</div>';
    fillTexts(list, items);
    panel.querySelector('form').hidden = !S.canWrite;
  }

  /* ---------- section buttons ---------- */
  function attach(units, lecture) {
    S.lecture = lecture;
    units.forEach(u => {
      if (u.querySelector('.fb-btn')) return;
      const b = document.createElement('button');
      b.className = 'fb-btn notes-only'; b.type = 'button';
      b.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M21 12a8 8 0 01-11.6 7.1L4 20l1-4.6A8 8 0 1121 12z"/></svg><span class="fb-n"></span><span class="fb-l">Ask or comment</span>';
      b.setAttribute('aria-label', 'Questions and comments on ' + (u.dataset.title || 'this section'));
      b.onclick = () => open(u);
      u.appendChild(b);
    });
    updateCounts();
  }
  // The same button on a page of the site. Called again when the page shows something else (another lab, another part).
  function attachPage(host, ctx, where) {
    if (!host) return;
    let b = host.querySelector(':scope > .fb-page');
    if (!b) {
      b = document.createElement('button');
      b.className = 'fb-btn fb-page'; b.type = 'button';
      b.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M21 12a8 8 0 01-11.6 7.1L4 20l1-4.6A8 8 0 1121 12z"/></svg><span class="fb-n"></span><span class="fb-l">Ask or comment</span>';
      b.onclick = () => openCtx(b._ctx);
      if (where === 'append') host.appendChild(b); else host.prepend(b);
    }
    b._ctx = Object.assign({ lec: 0, page: true }, ctx);
    b.dataset.fbId = ctx.id;
    b.setAttribute('aria-label', 'Questions and comments on ' + ctx.title);
    updateCounts();
  }
  function updateCounts() {
    if (useGiscus()) return;   // the counts would only be this browser's; GitHub holds the real threads
    document.querySelectorAll('.unit').forEach(u => {
      const n = forUnit(u.dataset.id).length, el = u.querySelector('.fb-n');
      if (el) el.textContent = n ? String(n) : '';
    });
    document.querySelectorAll('.fb-page').forEach(b => {
      const n = forUnit(b.dataset.fbId).length;
      b.querySelector('.fb-n').textContent = n ? String(n) : '';
    });
  }

  /* ---------- instructor page ---------- */
  function renderPage(host, lectures) {
    if (!host) return;
    const ae = document.activeElement;
    if (ae && ae.tagName === 'TEXTAREA' && host.contains(ae)) return;   // don't wipe an answer being typed
    const f = host.querySelector('.fb-filters');
    if (useGiscus()) {
      f.innerHTML = ''; host.querySelector('.fb-all').innerHTML = '';
      host.querySelector('.fb-sum').innerHTML = 'Students\' questions and comments are in the course\'s <a href="' + DISCUSSIONS + '" target="_blank" rel="noopener">GitHub Discussions</a>, one discussion per section or page, titled with its id (for example c04-s02-… or page:resources). GitHub notifies you of new comments; answer, mark answers and moderate there.';
      return;
    }
    if (!f.dataset.built) {
      f.dataset.built = '1';
      f.innerHTML = `
        <label>Lecture <select id="fbfL"><option value="">All</option>${lectures.filter(l => l.file).map(l => `<option value="${l.n}">${l.n} · ${esc(l.title)}</option>`).join('')}<option value="0">Other pages</option></select></label>
        <label>Type <select id="fbfK"><option value="">All</option>${Object.entries(KINDS).map(([k, v]) => `<option value="${k}">${v}</option>`).join('')}</select></label>
        <label>Status <select id="fbfS"><option value="open">Open</option><option value="">All</option><option value="resolved">Resolved</option></select></label>
        <button class="btn" id="fbExport">Export CSV</button>`;
      f.querySelectorAll('select').forEach(s => (s.onchange = () => renderPage(host, lectures)));
      f.querySelector('#fbExport').onclick = () => {
        const rows = [['lecture', 'section', 'type', 'author', 'anonymous', 'time', 'text', 'answer', 'resolved']];
        all().forEach(x => { const a = S.answers[x.key] || {}; rows.push([x.lec || 'page', x.unitTitle, KINDS[x.kind] || x.kind, S.mode === 'local' ? '' : (S.names[x.uid] || ''), x.anon ? 'yes' : 'no', new Date(x.ts).toISOString(), x.text, a.text || '', a.resolved ? 'yes' : 'no']); });
        const csv = rows.map(r => r.map(v => '"' + String(v).replace(/"/g, '""') + '"').join(',')).join('\n');
        window.CourseSave && window.CourseSave('course-feedback.csv', csv, 'text/csv');
      };
    }
    const L = f.querySelector('#fbfL').value, K = f.querySelector('#fbfK').value, St = f.querySelector('#fbfS').value;
    const items = all().filter(x => (!L || String(x.lec) === L) && (!K || x.kind === K) && (!St || (St === 'resolved') === !!(S.answers[x.key] || {}).resolved));
    const tot = all(), open = tot.filter(x => !(S.answers[x.key] || {}).resolved).length;
    host.querySelector('.fb-sum').textContent = `${tot.length} total · ${open} open · ${tot.filter(x => x.kind === 'typo').length} typo reports` + (S.mode === 'local' ? ' · saved in this browser only' : '');
    const list = host.querySelector('.fb-all');
    list.innerHTML = items.length ? items.map(x => itemHTML(x, true)).join('') : '<div class="fb-empty">Nothing matches these filters.</div>';
    fillTexts(list, items);
    if (S.owner) list.querySelectorAll('.fb-item').forEach(el => {
      const key = el.dataset.key, a = S.answers[key] || {};
      const box = document.createElement('div'); box.className = 'fb-reply';
      box.innerHTML = `<textarea rows="2" aria-label="Your answer" placeholder="Write an answer students will see"></textarea><div class="fb-row"><button class="btn primary" data-a="ans">Save answer</button><button class="btn" data-a="res">${a.resolved ? 'Reopen' : 'Mark resolved'}</button></div>`;
      box.querySelector('textarea').value = a.text || '';
      box.querySelector('[data-a=ans]').onclick = () => writeAnswer(key, { text: box.querySelector('textarea').value.trim(), ts: Date.now() }).catch(() => {});
      box.querySelector('[data-a=res]').onclick = () => writeAnswer(key, { resolved: !a.resolved, ts: Date.now() }).catch(() => {});
      el.appendChild(box);
    });
  }

  S.listeners.push(() => { renderPanel(); updateCounts(); });
  window.Feedback = {
    connect, attach, attachPage, open, close, renderPage,
    onChange(f) { S.listeners.push(f); },
    get isInstructor() { return S.owner; },
    get mode() { return S.mode; },
    count: () => all().length
  };
})();
