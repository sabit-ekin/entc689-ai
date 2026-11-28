/* Browser audit for section pages. Served by tools/serve.py at /__tools/audit.js.
   In the page:  await CourseAudit.section('4.2', { python: true })
   Returns a plain object of findings; empty arrays mean no problems found. */
(function () {
  'use strict';
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const errors = [];
  if (!window.__auditHooked) {
    window.__auditHooked = true;
    window.addEventListener('error', e => errors.push('error: ' + (e.message || e.type) + (e.filename ? ' @' + e.filename.split('/').pop() + ':' + e.lineno : '')));
    window.addEventListener('unhandledrejection', e => errors.push('rejection: ' + String(e.reason && e.reason.message || e.reason).slice(0, 200)));
    const ce = console.error.bind(console);
    console.error = (...a) => { errors.push('console.error: ' + a.map(x => String(x && x.message || x)).join(' ').slice(0, 200)); ce(...a); };
  }
  const D = () => window.CourseDebug;
  async function waitFor(fn, ms, step) { const t0 = Date.now(); while (Date.now() - t0 < ms) { if (fn()) return true; await sleep(step || 100); } return false; }

  function canvasDrawn(cv) {
    if (!cv.width || !cv.height) return false;
    try {
      const ctx = cv.getContext('2d'); if (!ctx) return true;
      const w = cv.width, h = cv.height, n = 24;
      let seen = new Set();
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
        const d = ctx.getImageData(Math.floor((i + 0.5) * w / n), Math.floor((j + 0.5) * h / n), 1, 1).data;
        if (d[3] > 0) seen.add((d[0] >> 3) + ',' + (d[1] >> 3) + ',' + (d[2] >> 3));
      }
      return seen.size >= 1;
    } catch (e) { return true; }
  }

  async function open(pid, slides) {
    const [n, m] = pid.split('.');
    const hash = `#lecture-${n}-${m}${slides ? '-slides' : ''}`;
    const chap = document.getElementById('chap');
    if (location.hash !== hash) location.hash = hash;
    const ok = await waitFor(() => chap.dataset.typeset === pid && D().units().length > 0 && D().slidesOn() === !!slides, 20000);
    await sleep(400);
    return ok;
  }

  async function section(pid, opts) {
    opts = opts || {};
    const out = { pid, loaded: false, units: 0, math: 0, mathErrors: [], dupIds: [], widgetErrors: [], blankCanvases: [], notesOverflowX: [], slideOverflow: [], python: [], exercises: [], errors: [], notes: [] };
    errors.length = 0;
    // start from a different page so the section is loaded fresh
    if ((document.getElementById('chap').dataset.typeset || '') === pid) { location.hash = '#home'; await sleep(300); document.getElementById('chap').dataset.typeset = ''; }
    out.loaded = await open(pid, false);
    if (!out.loaded) { out.errors = errors.slice(); out.notes.push('section did not finish loading/typesetting in 20 s'); return out; }
    const chap = document.getElementById('chap');
    const units = D().units();
    out.units = units.length;
    out.math = chap.querySelectorAll('mjx-container').length;
    chap.querySelectorAll('mjx-merror, [data-mjx-error]').forEach(e => out.mathErrors.push((e.getAttribute('data-mjx-error') || e.textContent || '').slice(0, 120)));
    // raw TeX left in text (delimiters that never got typeset)
    const walker = document.createTreeWalker(chap, NodeFilter.SHOW_TEXT);
    let node; while ((node = walker.nextNode())) {
      const p = node.parentElement; if (!p || p.closest('script, pre, code, textarea, mjx-container, .console')) continue;
      if (/\\\(|\\\)|\$\$|\\frac|\\class\{/.test(node.nodeValue)) out.mathErrors.push('raw TeX in text: ' + node.nodeValue.trim().slice(0, 80));
    }
    const ids = {}; document.querySelectorAll('[id]').forEach(e => { ids[e.id] = (ids[e.id] || 0) + 1; });
    out.dupIds = Object.keys(ids).filter(k => ids[k] > 1 && !/^MJX-/.test(k));
    chap.querySelectorAll('[data-widget-error]').forEach(e => out.widgetErrors.push(e.dataset.widget + ': ' + e.dataset.widgetError));
    // reveal blurred targets so their canvases are judged too
    chap.querySelectorAll('.reveal-target').forEach(t => t.classList.add('revealed'));
    window.dispatchEvent(new Event('resize')); await sleep(350);
    chap.querySelectorAll('[data-widget] canvas, .unit canvas:not(.ink-layer)').forEach(cv => {
      if (cv.classList.contains('ink-layer') || cv.classList.contains('runmap')) return;
      if (!cv.offsetParent) return;
      if (!canvasDrawn(cv)) { const u = cv.closest('.unit'); out.blankCanvases.push((u ? u.dataset.id : '?') + ' <' + ((cv.closest('[data-widget]') || {}).dataset || {}).widget + '>'); }
    });
    chap.querySelectorAll('[data-widget]').forEach(w => { if (!/^(predict|poll|logos|c1cheat|c1family|c1arena|c1hub|c4nb|c10pool)$/.test(w.dataset.widget) && !w.querySelector('canvas, svg') && !w.dataset.widgetError) out.notes.push('widget without canvas/svg: ' + w.dataset.widget); });
    // horizontal overflow in notes
    if (document.documentElement.scrollWidth > innerWidth + 1) out.notesOverflowX.push('page scrolls sideways: ' + document.documentElement.scrollWidth + ' > ' + innerWidth);
    chap.querySelectorAll('.unit *').forEach(e => {
      if (e.closest('.ed, pre, .eq, mjx-container, .tw, .console, svg, .ink-layer')) return;
      const r = e.getBoundingClientRect();
      if (r.width > 0 && r.right > innerWidth + 2) { const u = e.closest('.unit'); out.notesOverflowX.push((u ? u.dataset.id : '?') + ' ' + e.tagName.toLowerCase() + '.' + String(e.className).split(' ')[0]); }
    });
    out.notesOverflowX = [...new Set(out.notesOverflowX)].slice(0, 12);

    // python cells and exercises (real in-browser Python)
    if (opts.python) {
      for (const c of chap.querySelectorAll('.cell[data-cell]:not(.static)')) {
        if (c.closest('.exercise')) continue;
        const st = c.querySelector('.run-status'), btn = c.querySelector('[data-run]'); if (!btn) continue;
        st.textContent = ''; btn.click();
        const done = await waitFor(() => /Finished|raised an error|unavailable/i.test(st.textContent), 180000, 250);
        const txt = st.textContent, con = (c.querySelector('.console') || {}).textContent || '';
        if (!done) out.python.push(c.dataset.cell + ': TIMEOUT');
        else if (!/Finished/.test(txt)) out.python.push(c.dataset.cell + ': ' + txt + ' :: ' + con.trim().split('\n').slice(-2).join(' | ').slice(0, 220));
        else { const ms = +(txt.match(/(\d+) ms/) || [0, 0])[1]; if (ms > 6000) out.notes.push(c.dataset.cell + ' slow: ' + ms + ' ms'); if (/Warning/.test(con)) out.notes.push(c.dataset.cell + ' prints a warning: ' + (con.match(/.*Warning.*/) || [''])[0].slice(0, 140)); }
      }
      for (const ex of chap.querySelectorAll('.exercise[data-ex]')) {
        const id = ex.dataset.ex, ta = ex.querySelector('textarea'), btn = ex.querySelector('[data-check]'), st = ex.querySelector('.ex-state');
        const run = async code => {
          ta.value = code; ta.dispatchEvent(new Event('input', { bubbles: true }));
          st.textContent = ''; btn.click();
          await waitFor(() => /tests pass|raised an error|unavailable/i.test(st.textContent), 180000, 250);
          return st.textContent;
        };
        const starter = ex.dataset.starter || '', sol = ex.dataset.solution || '';
        const r1 = await run(starter);
        const r2 = await run(starter + '\n' + sol);
        if (/All tests pass/i.test(r1)) out.exercises.push(id + ': STARTER passes all tests');
        if (!/All tests pass/i.test(r2)) out.exercises.push(id + ': solution -> ' + r2 + ' :: ' + [...ex.querySelectorAll('ul.tests li.bad')].map(li => li.textContent.slice(0, 80)).join(' | ') + ' ' + ((ex.querySelector('.console') || {}).textContent || '').trim().slice(-160));
        ta.value = starter; ta.dispatchEvent(new Event('input', { bubbles: true }));
      }
      try { Object.keys(localStorage).filter(k => /^py-(cell|ex):/.test(k)).forEach(k => localStorage.removeItem(k)); } catch (e) { /* ignore */ }
    }

    // slides: does every unit fit?
    if (opts.slides !== false) {
      const ok = await open(pid, true);
      if (!ok) out.notes.push('slides view did not open');
      else {
        const us = D().units();
        for (let i = 0; i < us.length; i++) {
          D().show(i, 'all'); await sleep(140);
          const u = us[i];
          u.querySelectorAll('.reveal-target').forEach(t => t.classList.add('revealed'));
          const over = u.scrollHeight - u.clientHeight, overX = u.scrollWidth - u.clientWidth;
          if (u.dataset.fit && +u.dataset.fit < 84 && over <= 6) out.notes.push(u.dataset.id + ' shrunk to ' + u.dataset.fit + '% to fit');
          if (u.querySelector('.exercise')) { if (overX > 6) out.slideOverflow.push(u.dataset.id + ': +' + overX + 'px wide'); }
          else if (over > 6 || overX > 6) out.slideOverflow.push(`${u.dataset.id}: +${Math.max(0, over)}px tall at ${u.dataset.fit || 100}%${overX > 6 ? ', +' + overX + 'px wide' : ''} (slide ${u.clientHeight}px)`);
          u.querySelectorAll('[data-widget] canvas').forEach(cv => { if (cv.offsetParent && !cv.classList.contains('runmap') && !canvasDrawn(cv)) out.blankCanvases.push(u.dataset.id + ' (slide) <' + cv.closest('[data-widget]').dataset.widget + '>'); });
        }
        location.hash = location.hash.replace('-slides', '');
        await sleep(300);
      }
    }
    out.blankCanvases = [...new Set(out.blankCanvases)];
    out.errors = [...new Set(errors)].slice(0, 12);
    return out;
  }

  function brief(r) {
    const bad = {};
    ['mathErrors', 'dupIds', 'widgetErrors', 'blankCanvases', 'notesOverflowX', 'slideOverflow', 'python', 'exercises', 'errors', 'notes'].forEach(k => { if (r[k] && r[k].length) bad[k] = r[k]; });
    return { pid: r.pid, loaded: r.loaded, units: r.units, math: r.math, problems: bad };
  }
  async function many(pids, opts) { const res = []; for (const p of pids) res.push(brief(await section(p, opts))); return res; }

  window.CourseAudit = { section, many, brief };
})();
