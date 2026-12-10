/* Practice: the self-check block after each section's Take-aways (instructor, Dec 2026: gallery options 1A, 3A, 4A, 5A;
   design-concepts/exercise-options.html). Ungraded: results stay in this browser.

   <section class="unit practice" data-id="cNN-sMM-practice" data-title="Practice">
     <h3 class="sub">Practice</h3>
     <div class="practice" data-widget="practice">
       <div class="pq" data-type="choice" data-answer="2"> question … <ol><li>option<span class="why">why</span></li>…</ol>
         <div class="sol">optional detailed solution (ex-steps, ex-ans)</div></div>
       …
     </div>
   </section>

   Types (data-type): choice (data-confidence for "how sure are you?"), twotier, tf, cloze, num, order, bug, sort,
   critique, explain, estimate. The authoring rules are in CLAUDE.md; tools/check_lecture.py checks every item.
   A card stack: one question at a time, every option explained, retries (full credit first try, half after),
   the detailed solution in a panel over the card, a summary, "retry the ones I missed", and a panel that builds a prompt for making new problems in the student's own chatbot.
   All cards share one grid cell, so the block keeps the height of its tallest card (no jump on Next).
   window.Practice.parse / .build are reused by the part review page (#review-N, js/app.js). */
(function () {
  'use strict';
  const W = (window.Widgets = window.Widgets || {});
  const esc = s => String(s == null ? '' : s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const rng = seed => () => { seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
  function shuffle(a, seed) { const r = rng(seed), b = a.slice(); for (let i = b.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [b[i], b[j]] = [b[j], b[i]]; } return b; }
  const once = fn => { let d = false; return v => { if (!d) { d = true; fn(v); } }; };
  let uid = 0;
  function typeset(el) { const mj = window.MathJax; return mj && mj.startup && mj.startup.promise ? mj.startup.promise.then(() => mj.typesetPromise([el])).catch(() => {}) : Promise.resolve(); }
  const OK = '<b class="pz-ok">Right.</b> ', NO = '<b class="pz-no">Not quite.</b> ';
  const LET = 'ABCDEFGH';
  const fmtN = v => (Math.abs(v) >= 1000 ? Math.round(v).toLocaleString('en-US') : String(+v.toPrecision(4)));

  /* ---------------- parse one .pq into a plain item ---------------- */
  function parse(src) {
    const q = src.cloneNode(true);
    q.querySelectorAll('script').forEach(s => s.remove());
    const take = sel => { const n = q.querySelector(sel); if (!n) return ''; n.remove(); return n.innerHTML.trim(); };
    const takeEl = sel => { const n = q.querySelector(sel); if (n) n.remove(); return n; };
    const whyOf = li => { const w = li.querySelector(':scope > .why'); const t = w ? w.innerHTML.trim() : ''; if (w) w.remove(); return t; };
    const d = q.dataset;
    const it = { type: d.type || 'choice', src: d.src || '', sol: take(':scope > .sol'), why: take(':scope > .why'), hint: take(':scope > .hint') };
    switch (it.type) {
      case 'choice': { const ol = takeEl(':scope > ol, :scope > ul'); it.opts = ol ? [...ol.children].map(li => { const why = whyOf(li); return { html: li.innerHTML.trim(), why }; }) : []; it.ans = +d.answer; it.conf = q.hasAttribute('data-confidence'); break; }
      case 'twotier': { const a = takeEl(':scope > ol.a'), r = takeEl(':scope > ol.r'); it.a = a ? [...a.children].map(li => li.innerHTML.trim()) : []; it.r = r ? [...r.children].map(li => li.innerHTML.trim()) : []; it.ans = String(d.answer || '0,0').split(',').map(Number); break; }
      case 'tf': { it.truth = String(d.answer).toLowerCase() === 'true'; break; }
      case 'cloze': { const bank = takeEl(':scope > .bank'); it.extra = bank ? [...bank.children].map(x => x.innerHTML.trim()) : []; break; }
      case 'num': case 'estimate': it.ans = parseFloat(d.answer); it.tol = parseFloat(d.tol || '0'); it.unit = d.unit || ''; it.label = d.label || 'Answer'; it.min = parseFloat(d.min); it.max = parseFloat(d.max); it.log = q.hasAttribute('data-log'); break;
      case 'order': { const ol = takeEl(':scope > ol'), tr = takeEl(':scope > ul.trap'); it.code = !!(ol && ol.classList.contains('code')); it.items = ol ? [...ol.children].map(li => li.innerHTML.replace(/^\n+|\s+$/g, '')) : []; it.traps = tr ? [...tr.children].map(li => { const why = whyOf(li); return { html: li.innerHTML.replace(/^\n+|\s+$/g, ''), why }; }) : []; break; }
      case 'bug': { const ol = takeEl(':scope > ol'); it.lines = ol ? [...ol.children].map(li => ({ html: li.innerHTML.replace(/^\n+|\s+$/g, ''), hint: li.dataset.hint || '' })) : []; it.ans = +d.answer; break; }
      case 'sort': { const ul = takeEl(':scope > ul, :scope > ol'); it.bins = String(d.bins || '').split('|').map(s => s.trim()); it.cards = ul ? [...ul.children].map(li => { const why = whyOf(li); return { html: li.innerHTML.trim(), bin: +li.dataset.bin, why }; }) : []; break; }
      case 'critique': { it.ask = take(':scope > .ask'); const rep = takeEl(':scope > .reply'); it.sents = rep ? [...rep.querySelectorAll('.s')].map(s => { const why = whyOf(s); return { html: s.innerHTML.trim(), bad: s.classList.contains('bad'), why }; }) : []; break; }
      case 'explain': { it.model = take(':scope > .model'); const ul = takeEl(':scope > ul.ideas'); it.ideas = ul ? [...ul.children].map(li => li.innerHTML.trim()) : []; break; }
    }
    it.stem = q.innerHTML.trim();
    it.label = it.label || 'Answer';
    // a short plain-text name for the summary list
    // (math kept whole, so MathJax can render it; cut at a word boundary)
    const tmp = document.createElement('div'); tmp.innerHTML = it.stem || it.ask || '';
    tmp.querySelectorAll('.gap').forEach(g => (g.textContent = '___'));
    const toks = tmp.textContent.replace(/\s+/g, ' ').trim().match(/\\\(.*?\\\)|\S+/g) || [];
    let sh = '', n = 0;
    for (const w of toks) { if (n + w.length > 72 && sh) { sh += ' …'; break; } sh += (sh ? ' ' : '') + (w.startsWith('\\(') ? w : esc(w)); n += w.startsWith('\\(') ? Math.min(w.length, 12) : w.length + 1; }
    it.short = sh;
    return it;
  }

  /* ---------------- renderers: R[type](box, item, api) ----------------
     api.done(score 0..1) once the item is finished; api.tried() after the first attempt (shows the solution button). */
  const R = {};
  const fb = (box, html) => { const f = box.querySelector('.pz-fb'); f.innerHTML = html; typeset(f); };
  const FB = '<div class="pz-fb" aria-live="polite"></div>';
  const stem = it => (it.stem ? `<div class="pz-q">${it.stem}</div>` : '');

  R.choice = (box, it, api) => {
    const C = [['Guessing', 1, 0], ['Fairly sure', 2, -2], ['Certain', 3, -6]];
    let tries = 0, conf = -1;
    box.innerHTML = stem(it) + `<div class="pz-opts">${it.opts.map((o, k) => `<button type="button" class="pz-opt" data-k="${k}"><span class="pz-key">${LET[k]}</span><span>${o.html}</span></button>`).join('')}</div>`
      + (it.conf ? `<div class="pz-sub">How sure are you? Choose before you answer.</div><div class="pz-conf">${C.map((c, k) => `<button type="button" class="pz-opt" data-cf="${k}"><b>${c[0]}</b><small>right +${c[1]} · wrong ${c[2] ? '−' + -c[2] : '0'}</small></button>`).join('')}</div>` : '') + FB;
    const bs = [...box.querySelectorAll('.pz-opts > [data-k]')], cs = [...box.querySelectorAll('[data-cf]')];
    cs.forEach(b => (b.onclick = () => { conf = +b.dataset.cf; cs.forEach(x => x.classList.toggle('sel', x === b)); }));
    bs.forEach(b => (b.onclick = () => {
      if (it.conf && conf < 0 && !tries) { fb(box, 'First say how sure you are.'); return; }
      const k = +b.dataset.k, ok = k === it.ans; tries++; api.tried();
      b.classList.add(ok ? 'right' : 'wrong'); b.disabled = true;
      let pts = '';
      if (it.conf && tries === 1) {
        const p = ok ? C[conf][1] : C[conf][2]; cs.forEach(x => (x.disabled = true));
        pts = `<b>${p > 0 ? '+' : ''}${p} point${Math.abs(p) === 1 ? '' : 's'}.</b> ` + (ok ? (conf === 0 ? 'You knew more than you thought. ' : '') : (conf === 2 ? 'Certain and wrong is the costly case: it points to a misconception worth fixing now. ' : ''));
      }
      fb(box, (ok ? OK : NO) + pts + (it.opts[k].why || '') + (ok ? (it.why ? ' ' + it.why : '') : ' Try another option.'));
      if (ok) { bs.forEach(x => (x.disabled = true)); api.done(tries === 1 ? 1 : 0.5); }
    }));
  };

  R.twotier = (box, it, api) => {
    const grp = (g, arr) => `<div class="pz-opts g-${g}">${arr.map((o, k) => `<button type="button" class="pz-opt" data-k="${k}"><span class="pz-key">${LET[k]}</span><span>${o}</span></button>`).join('')}</div>`;
    box.innerHTML = stem(it) + `<div class="pz-sub">1 · Your answer</div>${grp('a', it.a)}<div class="pz-sub">2 · Your reason</div>${grp('r', it.r)}<div class="pz-row"><button type="button" class="btn primary pz-go" disabled>Check</button></div>` + FB;
    const s = { a: -1, r: -1 }, go = box.querySelector('.pz-go'); let tries = 0;
    ['a', 'r'].forEach(g => box.querySelectorAll(`.g-${g} .pz-opt`).forEach(b => (b.onclick = () => {
      s[g] = +b.dataset.k; box.querySelectorAll(`.g-${g} .pz-opt`).forEach(x => (x.className = 'pz-opt' + (+x.dataset.k === s[g] ? ' sel' : '')));
      go.disabled = s.a < 0 || s.r < 0;
    })));
    go.onclick = () => {
      tries++; api.tried();
      const A = s.a === it.ans[0], Rr = s.r === it.ans[1];
      ['a', 'r'].forEach((g, i) => box.querySelectorAll(`.g-${g} .pz-opt`).forEach(x => { if (+x.dataset.k === s[g]) x.className = 'pz-opt ' + (s[g] === it.ans[i] ? 'right' : 'wrong'); }));
      if (A && Rr) { box.querySelectorAll('.pz-opt').forEach(x => (x.disabled = true)); go.disabled = true; fb(box, OK + it.why); api.done(tries === 1 ? 1 : 0.5); return; }
      fb(box, NO + (A ? '<b>Right answer, wrong reason.</b> Look again at the reason. ' : Rr ? 'Your reason is right, but it leads to a different answer. ' : '') + 'Change your picks and check again.');
    };
  };

  R.tf = (box, it, api) => {
    // the statement: words are clickable; <mark data-fix data-alts> is the phrase that makes it false
    const holder = document.createElement('div'); holder.innerHTML = it.stem;
    const toks = [];
    (function walk(node) {
      [...node.childNodes].forEach(n => {
        if (n.nodeType === 3) (n.textContent.match(/\\\(.*?\\\)|\S+/g) || []).forEach(w => toks.push({ html: esc(w) }));
        else if (n.nodeType === 1 && n.tagName === 'MARK') toks.push({ html: n.innerHTML, bad: true, fix: n.dataset.fix || '', alts: (n.dataset.alts || '').split('|').filter(Boolean) });
        else if (n.nodeType === 1 && /^(P|DIV|SPAN)$/.test(n.tagName)) walk(n);
        else if (n.nodeType === 1) toks.push({ html: n.outerHTML });
      });
    })(holder);
    const bad = toks.find(t => t.bad);
    box.innerHTML = `<div class="pz-sub">True or false?</div><div class="pz-stmt">${toks.map((t, i) => `<span class="pz-tok" data-i="${i}">${t.html}</span>`).join(' ')}</div>
      <div class="pz-tf"><button type="button" class="pz-opt" data-v="1">True</button><button type="button" class="pz-opt" data-v="0">False</button></div><div class="pz-fix" hidden></div>` + FB;
    const st = box.querySelector('.pz-stmt'), tf = [...box.querySelectorAll('[data-v]')], fx = box.querySelector('.pz-fix');
    let score = 1;
    tf.forEach(b => (b.onclick = () => {
      const saidTrue = b.dataset.v === '1', ok = saidTrue === it.truth; api.tried();
      tf.forEach(x => (x.disabled = true)); b.classList.add(ok ? 'right' : 'wrong');
      if (it.truth || !bad) { if (!ok) tf.find(x => x !== b).classList.add('right'); fb(box, (ok ? OK : NO) + (it.truth ? 'It is true. ' : 'It is false. ') + it.why); api.done(ok ? 1 : 0); return; }
      if (!ok) { score = 0.5; tf[1].classList.add('right'); }
      fb(box, (ok ? OK : NO) + 'It is false. <b>Now click the word or phrase that makes it false.</b>');
      st.classList.add('pick');
      st.querySelectorAll('.pz-tok').forEach(t => { t.tabIndex = 0; t.setAttribute('role', 'button'); });
    }));
    const pickTok = t => {
      if (!st.classList.contains('pick')) return;
      if (!toks[+t.dataset.i].bad) { score = Math.min(score, 0.5); fb(box, 'That part is fine. Look for the word that claims too much, or the wrong one.'); return; }
      st.classList.remove('pick'); st.querySelectorAll('.pz-tok').forEach(x => { x.removeAttribute('tabindex'); x.removeAttribute('role'); });
      t.classList.add('bad');
      const choices = shuffle([bad.fix, ...bad.alts], bad.fix.length + 7);
      fx.hidden = false; fx.innerHTML = '<span class="pz-sub">Replace it with</span>' + choices.map(c => `<button type="button" class="pz-chip" data-f="${esc(c)}">${c}</button>`).join('');
      typeset(fx); fb(box, 'Found it. Which replacement makes the statement true?');
      fx.querySelectorAll('.pz-chip').forEach(c => (c.onclick = () => {
        if (c.dataset.f !== bad.fix) { c.classList.add('wrong'); score = Math.min(score, 0.5); fb(box, NO + 'With that, the statement is still false. Try another.'); return; }
        c.classList.add('right'); fx.querySelectorAll('.pz-chip').forEach(x => (x.disabled = true));
        t.insertAdjacentHTML('afterend', ` <span class="pz-tok fix">${bad.fix}</span>`); typeset(st);
        fb(box, OK + it.why); api.done(score);
      }));
    };
    st.addEventListener('click', e => { const t = e.target.closest('.pz-tok'); if (t) pickTok(t); });
    st.addEventListener('keydown', e => { const t = e.target.closest('.pz-tok'); if (t && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); e.stopPropagation(); pickTok(t); } });
  };

  R.cloze = (box, it, api) => {
    const holder = document.createElement('div'); holder.innerHTML = it.stem;
    const gaps = [...holder.querySelectorAll('.gap')], answers = gaps.map(g => g.innerHTML.trim());
    gaps.forEach((g, i) => { const b = document.createElement('button'); b.type = 'button'; b.className = 'pz-gap'; b.dataset.g = i; b.setAttribute('aria-label', 'Blank ' + (i + 1)); b.innerHTML = '&nbsp;'; g.replaceWith(b); });
    const bank = shuffle(answers.concat(it.extra), 11 + answers.length * 3);
    box.innerHTML = `<div class="pz-q pz-cl">${holder.innerHTML}</div><div class="pz-sub">Tap a word to fill the next empty blank; tap a filled blank to empty it.</div>
      <div class="pz-bank">${bank.map((t, i) => `<button type="button" class="pz-chip" data-ci="${i}">${t}</button>`).join('')}</div><div class="pz-row"><button type="button" class="btn primary pz-go">Check</button></div>` + FB;
    const blanks = [...box.querySelectorAll('.pz-gap')], chips = [...box.querySelectorAll('.pz-bank .pz-chip')], fill = blanks.map(() => -1);
    let first = true;
    const paint = i => { const b = blanks[i]; b.innerHTML = fill[i] < 0 ? '&nbsp;' : bank[fill[i]]; b.classList.remove('right', 'wrong'); typeset(b); };
    chips.forEach(c => (c.onclick = () => { const i = fill.indexOf(-1); if (i < 0) return; fill[i] = +c.dataset.ci; c.hidden = true; paint(i); }));
    blanks.forEach((b, i) => (b.onclick = () => { if (fill[i] < 0 || b.classList.contains('right')) return; chips[fill[i]].hidden = false; fill[i] = -1; paint(i); }));
    box.querySelector('.pz-go').onclick = () => {
      if (fill.includes(-1)) { fb(box, 'Fill every blank first.'); return; }
      api.tried(); let right = 0;
      blanks.forEach((b, i) => { const ok = bank[fill[i]] === answers[i]; b.classList.add(ok ? 'right' : 'wrong'); right += ok; });
      if (right === blanks.length) { fb(box, OK + it.why); box.querySelector('.pz-go').disabled = true; api.done(first ? 1 : 0.5); }
      else fb(box, NO + `${right} of ${blanks.length} blanks are right. Tap an orange blank to empty it, then try again.`);
      first = false;
    };
  };

  // reads a typed number; NaN when the whole entry is not one. Accepted: an optional sign (also the minus sign −),
  // decimals (1.5, .5, 1.), scientific notation (2e-3), thousands commas only in groups of three (12,345.6),
  // a simple fraction a/b (3/4, -1/2.5) and, when the answer is in percent, a trailing % (the number stays in percent).
  // "1,5", "1garbage", "1/0" and "" are rejected rather than read as a wrong or partial number.
  const NUM = /^[+-]?(?:\d{1,3}(?:,\d{3})+(?:\.\d*)?|\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i;
  function parseNum(text, unit) {
    let t = String(text == null ? '' : text).trim().replace(/[\u2212\u2012\u2013]/g, '-').replace(/\s*([/%])\s*/g, '$1');   // spaces only around / and %
    if (unit === '%' && t.endsWith('%')) t = t.slice(0, -1);
    const one = x => (NUM.test(x) ? Number(x.replace(/,/g, '')) : NaN);
    const f = t.split('/');
    if (f.length === 2) { const a = one(f[0]), b = one(f[1]); return b ? a / b : NaN; }
    return f.length === 1 ? one(t) : NaN;
  }

  R.num = (box, it, api) => {
    const id = 'pzn' + (++uid); let tries = 0, done = false;
    box.innerHTML = stem(it) + `<div class="pz-num"><label for="${id}">${it.label}</label><input id="${id}" inputmode="decimal" autocomplete="off" spellcheck="false"><span>${it.unit}</span><button type="button" class="btn primary pz-go">Check</button></div>` + FB;
    const inp = box.querySelector('input');
    const check = () => {
      if (done) return;
      const v = parseNum(inp.value, it.unit);
      if (!isFinite(v)) { fb(box, 'Please enter a number, such as 0.25, -3, 1,200, 2e-3 or 3/4.'); inp.focus(); return; }
      tries++; api.tried();
      const ok = Math.abs(v - it.ans) <= it.tol + 1e-12;
      if (ok) { done = true; inp.disabled = true; box.querySelector('.pz-go').disabled = true; }
      fb(box, ok ? OK + (it.why || `The answer is ${fmtN(it.ans)}${it.unit ? ' ' + it.unit : ''}.`) : NO + (it.hint || 'Check your working.') + (it.sol ? ' The detailed solution is below the card.' : ''));
      if (ok) api.done(tries === 1 ? 1 : 0.5);
    };
    box.querySelector('.pz-go').onclick = check;
    inp.addEventListener('keydown', e => { if (e.key === 'Enter') check(); });
  };

  R.estimate = (box, it, api) => {
    const id = 'pze' + (++uid);
    const lo = it.min, hi = it.max, start = lo + (hi - lo) * 0.18;
    const val = v => (it.log ? Math.pow(10, v) : v);
    box.innerHTML = stem(it) + `<div class="pz-est"><label for="${id}">Your estimate</label><input id="${id}" type="range" min="${lo}" max="${hi}" step="${(hi - lo) / 400}" value="${start}"><output class="pz-big">${fmtN(val(start))}</output></div>
      <div class="pz-row"><button type="button" class="btn primary pz-go">Lock it in</button></div>` + FB;
    const sl = box.querySelector('input'), out = box.querySelector('output'), go = box.querySelector('.pz-go');
    sl.oninput = () => (out.textContent = fmtN(val(+sl.value)));
    go.onclick = () => {
      api.tried(); const g = val(+sl.value), r = Math.max(g / it.ans, it.ans / g);
      sl.disabled = go.disabled = true;
      fb(box, (r <= 1.1 ? OK + 'Within 10%. ' : r <= 2 ? '<b class="pz-ok">Close:</b> within a factor of 2. ' : `<b class="pz-no">Off by a factor of ${r.toFixed(1)}.</b> `) + `The exact value is <b>${fmtN(it.ans)}${it.unit ? ' ' + it.unit : ''}</b>. ${it.why}`);
      api.done(r <= 1.1 ? 1 : r <= 2 ? 0.5 : 0);
    };
  };

  R.order = (box, it, api) => {
    const all = it.items.map((html, i) => ({ html, i })).concat(it.traps.map((t, k) => ({ html: t.html, i: 100 + k, trap: true, why: t.why })));
    const pool = shuffle(all, 5 + all.length * 7), ans = [];
    let first = true;
    box.innerHTML = stem(it) + `<div class="pz-ord"><div><div class="pz-sub">Pieces · tap to add</div><div class="pz-lines pz-pool"></div></div><div><div class="pz-sub">Your answer · tap to remove</div><div class="pz-lines pz-ans"></div></div></div>
      <div class="pz-row"><button type="button" class="btn primary pz-go">Check</button><button type="button" class="btn pz-clr">Clear</button></div>` + FB;
    const P = box.querySelector('.pz-pool'), A = box.querySelector('.pz-ans');
    const line = (x, k, w) => `<button type="button" class="pz-ln${it.code ? ' code' : ''}" data-w="${w}" data-k="${k}">${it.code ? '' : `<span class="pz-n">${w === 'a' ? k + 1 : '•'}</span>`}<span>${x.html}</span></button>`;
    function draw(marks) {
      P.innerHTML = pool.map((x, k) => line(x, k, 'p')).join(''); A.innerHTML = ans.map((x, k) => line(x, k, 'a')).join('');
      if (marks) [...A.children].forEach((b, k) => b.classList.add(marks[k] ? 'right' : 'wrong'));
      P.querySelectorAll('button').forEach(b => (b.onclick = () => { ans.push(pool.splice(+b.dataset.k, 1)[0]); draw(); }));
      A.querySelectorAll('button').forEach(b => (b.onclick = () => { pool.push(ans.splice(+b.dataset.k, 1)[0]); draw(); }));
      typeset(P); typeset(A);
    }
    box.querySelector('.pz-go').onclick = () => {
      if (!ans.length) { fb(box, 'Tap the pieces in order first.'); return; }
      api.tried();
      const marks = ans.map((x, k) => !x.trap && x.i === k), trap = ans.find(x => x.trap);
      const ok = ans.length === it.items.length && marks.every(Boolean);
      draw(marks);
      if (ok) { [...box.querySelectorAll('.pz-ln')].forEach(b => (b.disabled = true)); box.querySelector('.pz-go').disabled = box.querySelector('.pz-clr').disabled = true; fb(box, OK + it.why); api.done(first ? 1 : 0.5); }
      else fb(box, NO + (trap ? 'One piece does not belong: ' + trap.why : ans.length < it.items.length ? `You have ${ans.length} of ${it.items.length} pieces.` : 'Green pieces are in the right place; move the orange ones.'));
      first = false;
    };
    box.querySelector('.pz-clr').onclick = () => { while (ans.length) pool.push(ans.pop()); draw(); };
    draw();
  };

  R.bug = (box, it, api) => {
    let tries = 0;
    box.innerHTML = stem(it) + `<div class="pz-lines">${it.lines.map((l, i) => `<button type="button" class="pz-ln code" data-i="${i}"><span class="pz-n">${i + 1}</span><span>${l.html}</span></button>`).join('')}</div>` + FB;
    const ls = [...box.querySelectorAll('.pz-ln')];
    ls.forEach(b => (b.onclick = () => {
      const i = +b.dataset.i; tries++; api.tried();
      if (i === it.ans) { b.classList.add('right'); ls.forEach(x => (x.disabled = true)); fb(box, OK + it.why); api.done(tries === 1 ? 1 : 0.5); }
      else { b.classList.add('ok'); fb(box, (it.lines[i].hint || 'This line is fine.') + ' Pick another line.'); }
    }));
  };

  R.sort = (box, it, api) => {
    const PAL = ['p-blue', 'p-green', 'p-orange', 'p-purple', 'p-teal', 'p-gold'];
    const order = shuffle(it.cards.map((_, i) => i), 3 + it.cards.length), where = it.cards.map(() => -1);
    let sel = -1, first = true;
    box.innerHTML = stem(it) + `<div class="pz-sub">Tap a card, then the box it belongs in. Tap a placed card to take it back.</div><div class="pz-bank"></div>
      <div class="pz-bins" style="--nb:${it.bins.length}">${it.bins.map((b, k) => `<div class="pz-bin ${PAL[k % PAL.length]}" role="button" tabindex="0" data-b="${k}"><b>${esc(b)}</b></div>`).join('')}</div>
      <div class="pz-row"><button type="button" class="btn primary pz-go">Check</button></div>` + FB;
    const bank = box.querySelector('.pz-bank'), bins = [...box.querySelectorAll('.pz-bin')];
    function draw(check) {
      bank.innerHTML = ''; bins.forEach(b => b.querySelectorAll('.pz-chip').forEach(c => c.remove()));
      order.forEach(k => {
        const x = it.cards[k], c = document.createElement('button'); c.type = 'button';
        c.className = 'pz-chip' + (k === sel ? ' sel' : '') + (check && where[k] >= 0 ? (where[k] === x.bin ? ' right' : ' wrong') : '');
        c.innerHTML = x.html; c.setAttribute('aria-pressed', String(k === sel));
        c.onclick = e => { e.stopPropagation(); if (where[k] >= 0) { if (check && where[k] === x.bin) return; where[k] = -1; sel = -1; } else sel = sel === k ? -1 : k; draw(); };
        (where[k] < 0 ? bank : bins[where[k]]).appendChild(c);
      });
      typeset(box.querySelector('.pz-bins')); typeset(bank);
    }
    const drop = k => { if (sel < 0) { fb(box, 'Tap a card first.'); return; } where[sel] = k; sel = -1; draw(); };
    bins.forEach((b, k) => { b.onclick = () => drop(k); b.onkeydown = e => { if (e.target === b && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); e.stopPropagation(); drop(k); } }; });
    box.querySelector('.pz-go').onclick = () => {
      if (where.includes(-1)) { fb(box, 'Place every card first.'); return; }
      api.tried();
      const wrong = it.cards.map((x, k) => k).filter(k => where[k] !== it.cards[k].bin);
      draw(true);
      if (!wrong.length) { box.querySelector('.pz-go').disabled = true; fb(box, OK + it.why); api.done(first ? 1 : 0.5); }
      else fb(box, NO + `${it.cards.length - wrong.length} of ${it.cards.length} placed correctly. ` + (it.cards[wrong[0]].why ? 'Hint: ' + it.cards[wrong[0]].why + ' ' : '') + 'Tap an orange card to take it back.');
      first = false;
    };
    draw();
  };

  R.critique = (box, it, api) => {
    box.innerHTML = stem(it) + `<div class="pz-chat"><div class="u">${it.ask}</div><div class="pz-who">Chatbot answer (written for this exercise)</div>
      <div class="a">${it.sents.map((s, i) => `<button type="button" class="pz-s" data-i="${i}" aria-pressed="false">${s.html}</button>`).join(' ')}</div></div>
      <div class="pz-sub">Tap every sentence that is wrong, then check.</div><div class="pz-row"><button type="button" class="btn primary pz-go">Check my flags</button></div>` + FB;
    const ss = [...box.querySelectorAll('.pz-s')], go = box.querySelector('.pz-go');
    ss.forEach(s => (s.onclick = () => { if (go.disabled) return; s.classList.toggle('flag'); s.setAttribute('aria-pressed', String(s.classList.contains('flag'))); }));
    go.onclick = () => {
      api.tried(); go.disabled = true;
      let caught = 0, fa = 0; const nbad = it.sents.filter(s => s.bad).length, notes = [];
      ss.forEach((s, i) => {
        const f = s.classList.contains('flag'), b = it.sents[i].bad; s.classList.remove('flag'); s.disabled = true;
        if (b && f) { s.classList.add('caught'); caught++; } else if (b) s.classList.add('missed'); else if (f) { s.classList.add('false'); fa++; }
        if (b) notes.push(`<li><b>${f ? 'Caught' : 'Missed'}:</b> ${it.sents[i].why}</li>`);
      });
      fb(box, `<b>${caught} of ${nbad} error${nbad === 1 ? '' : 's'} caught${fa ? `; ${fa} correct sentence${fa > 1 ? 's' : ''} flagged by mistake` : ''}.</b><ul>${notes.join('')}</ul>`);
      api.done(Math.max(0, (caught - fa) / nbad));
    };
  };

  R.explain = (box, it, api, key) => {
    const id = 'pzx' + (++uid), sk = 'practice-text:' + key;
    let saved = ''; try { saved = localStorage.getItem(sk) || ''; } catch (e) { /* storage off */ }
    box.innerHTML = `<label class="pz-q" for="${id}">${it.stem}</label><textarea id="${id}" class="pz-ta" placeholder="Write it in your own words first.">${esc(saved)}</textarea>
      <div class="pz-row"><button type="button" class="btn primary pz-go">Compare with a model answer</button><small class="pz-note">Saved in this browser only.</small></div>
      <div class="pz-cmp" hidden><div class="pz-model"><b>Model answer.</b> ${it.model}</div><div class="pz-sub">Tick the ideas your answer contains</div>${it.ideas.map((t, k) => `<label class="pz-chk"><input type="checkbox" data-k="${k}"><span>${t}</span></label>`).join('')}</div>` + FB;
    const ta = box.querySelector('textarea'), cmp = box.querySelector('.pz-cmp');
    ta.oninput = () => { try { localStorage.setItem(sk, ta.value); } catch (e) { /* storage off */ } };
    box.querySelector('.pz-go').onclick = () => {
      if (ta.value.trim().length < 15) { ta.focus(); fb(box, 'Write at least a sentence before you look: that is where the learning happens.'); return; }
      api.tried(); cmp.hidden = false; typeset(cmp);
      const boxes = [...cmp.querySelectorAll('input')];
      const upd = () => { const n = boxes.filter(b => b.checked).length; fb(box, `You covered <b>${n} of ${boxes.length}</b> key ideas.` + (n === boxes.length ? ' Complete.' : ' Add what is missing to your answer.')); if (n === boxes.length) api.done(1); };
      boxes.forEach(b => (b.onchange = upd)); upd();
    };
  };

  /* ---------------- answers for print and for the part review's "answer key" ---------------- */
  function answerHTML(it) {
    switch (it.type) {
      case 'choice': return `${LET[it.ans]}. ${it.opts[it.ans].html}`;
      case 'twotier': return `${LET[it.ans[0]]}. ${it.a[it.ans[0]]} · reason ${LET[it.ans[1]]}. ${it.r[it.ans[1]]}`;
      case 'tf': { const m = document.createElement('div'); m.innerHTML = it.stem; const mk = m.querySelector('mark'); return it.truth ? 'True.' : 'False' + (mk ? `: replace “${mk.innerHTML}” with “${mk.dataset.fix}”.` : '.'); }
      case 'cloze': { const m = document.createElement('div'); m.innerHTML = it.stem; return [...m.querySelectorAll('.gap')].map((g, i) => `(${i + 1}) ${g.innerHTML}`).join('; '); }
      case 'num': case 'estimate': return `${fmtN(it.ans)}${it.unit ? ' ' + it.unit : ''}`;
      case 'order': return '<ol>' + it.items.map(x => `<li>${it.code ? `<code>${x}</code>` : x}</li>`).join('') + '</ol>';
      case 'bug': return `Line ${it.ans + 1}.`;
      case 'sort': return it.bins.map((b, k) => `<b>${esc(b)}:</b> ` + it.cards.filter(c => c.bin === k).map(c => c.html).join(', ')).join('<br>');
      case 'critique': return 'Wrong: ' + it.sents.filter(s => s.bad).map(s => `“${s.html}” ${s.why}`).join(' ');
      case 'explain': return it.model;
    }
    return '';
  }
  function printHTML(items) {
    return '<ol class="pz-plist">' + items.map(it => {
      let body = '';
      if (it.type === 'choice') body = '<ol type="A">' + it.opts.map(o => `<li>${o.html}</li>`).join('') + '</ol>';
      if (it.type === 'twotier') body = '<p>Answer:</p><ol type="A">' + it.a.map(o => `<li>${o}</li>`).join('') + '</ol><p>Reason:</p><ol type="A">' + it.r.map(o => `<li>${o}</li>`).join('') + '</ol>';
      if (it.type === 'tf') { const m = document.createElement('div'); m.innerHTML = it.stem; m.querySelectorAll('mark').forEach(x => x.replaceWith(...x.childNodes)); return `<li><div>True or false? ${m.innerHTML}</div><div class="pz-pa"><b>Answer.</b> ${answerHTML(it)} ${it.why}${it.sol ? `<div>${it.sol}</div>` : ''}</div></li>`; }
      if (it.type === 'cloze') { const m = document.createElement('div'); m.innerHTML = it.stem; m.querySelectorAll('.gap').forEach(g => (g.outerHTML = '_______')); return `<li><div>${m.innerHTML}</div><p>Words: ${shuffle([...it.extra, ...[...new DOMParser().parseFromString(it.stem, 'text/html').querySelectorAll('.gap')].map(g => g.innerHTML)], 9).join(' · ')}</p><div class="pz-pa"><b>Answer.</b> ${answerHTML(it)}</div></li>`; }
      if (it.type === 'order') body = '<ul>' + shuffle(it.items.concat(it.traps.map(t => t.html)), 4).map(x => `<li>${it.code ? `<code>${x}</code>` : x}</li>`).join('') + '</ul>';
      if (it.type === 'bug') body = '<ol>' + it.lines.map(l => `<li><code>${l.html}</code></li>`).join('') + '</ol>';
      if (it.type === 'sort') body = `<p>Boxes: ${it.bins.map(esc).join(' · ')}</p><ul>` + it.cards.map(c => `<li>${c.html}</li>`).join('') + '</ul>';
      if (it.type === 'critique') body = `<p><i>${it.ask}</i></p><p>${it.sents.map(s => s.html).join(' ')}</p>`;
      const stemH = it.type === 'critique' && !it.stem ? 'Which sentences of this chatbot answer are wrong?' : it.stem;
      return `<li><div>${stemH}</div>${body}<div class="pz-pa"><b>Answer.</b> ${answerHTML(it)}${it.type !== 'critique' && it.why && it.type !== 'explain' ? ' ' + it.why : ''}${it.sol ? `<div class="pz-psol"><b>Detailed solution.</b> ${it.sol}</div>` : ''}</div></li>`;
    }).join('') + '</ol>';
  }

  /* ---------------- the card stack ---------------- */
  function build(el, items, opt) {
    opt = opt || {};
    el.classList.add('practice');
    const live = document.createElement('div'); live.className = 'pz-live';
    const pr = document.createElement('div'); pr.className = 'pz-print'; pr.innerHTML = `<div class="pz-ptitle">${esc(opt.title || 'Practice')}</div>` + printHTML(items);
    el.innerHTML = ''; el.append(live, pr);
    el.addEventListener('keydown', e => { if ((e.key === ' ' || e.key === 'Enter' || e.key.startsWith('Arrow')) && e.target.closest('button, [role=button], input, textarea')) e.stopPropagation(); });

    // the cards share one grid cell; lock its height (tallest card plus room for feedback) so nothing jumps,
    // and let a card scroll inside if its feedback runs longer
    let lockCards = () => {};
    function run(idx) {
      const sc = {}, tried = {}; let i = 0;
      live.innerHTML = `<div class="pz-h"><b>${esc(opt.title || 'Practice')}</b><span class="pz-dots" role="group" aria-label="Questions">${idx.map((_, k) => `<button type="button" title="Question ${k + 1}" aria-label="Question ${k + 1}"></button>`).join('')}<button type="button" class="sum" title="Summary" aria-label="Summary"></button></span></div>
        <div class="pz-b"><div class="pz-cards"></div><div class="pz-solp" hidden role="region" aria-label="Detailed solution"><div class="pz-solh"><b>Detailed solution</b><button type="button" class="pz-x">Close</button></div><div class="pz-solb"></div></div>${opt.gen ? genPanelHTML() : ''}</div>
        <div class="pz-f"><button type="button" class="btn pz-prev">Previous</button><button type="button" class="btn pz-sol" hidden>Show the detailed solution</button><span class="pz-cnt" aria-live="polite"></span><button type="button" class="btn primary pz-next">Next</button></div>${opt.gen ? '<div class="pz-g"><button type="button" class="pz-genb">Make new problems with your own chatbot</button><span>a ready prompt and how to use it</span></div>' : ''}`;
      const cards = live.querySelector('.pz-cards'), dots = [...live.querySelectorAll('.pz-dots button')];
      const prev = live.querySelector('.pz-prev'), next = live.querySelector('.pz-next'), solB = live.querySelector('.pz-sol'), cnt = live.querySelector('.pz-cnt');
      const solP = live.querySelector('.pz-solp'), solBody = live.querySelector('.pz-solb');
      const cardEls = idx.map((n, k) => {
        const c = document.createElement('div'); c.className = 'pz-card';
        const it = items[n];
        if (it.src) c.insertAdjacentHTML('afterbegin', `<div class="pz-src">From ${esc(it.src)}</div>`);
        const body = document.createElement('div'); c.appendChild(body); cards.appendChild(c);
        const fn = R[it.type];
        if (!fn) { body.innerHTML = `<p>Unknown question type “${esc(it.type)}”.</p>`; return c; }
        fn(body, it, { done: once(s => { sc[k] = s; paint(); }), tried: () => { tried[k] = true; paint(); } }, (opt.key || 'p') + ':' + n);
        return c;
      });
      const sum = document.createElement('div'); sum.className = 'pz-card pz-sum'; cards.appendChild(sum);
      const all = cardEls.concat([sum]);
      function paint() {
        dots.forEach((d, k) => {
          d.className = (k === i ? 'on ' : '') + (k === idx.length ? 'sum' : sc[k] == null ? '' : sc[k] === 1 ? 'r' : sc[k] > 0 ? 'h' : 'w');
          const state = k === idx.length ? '' : sc[k] == null ? (tried[k] ? ', tried' : '') : sc[k] === 1 ? ', right first try' : sc[k] > 0 ? ', right after a retry' : ', missed';
          d.setAttribute('aria-label', (k === idx.length ? 'Summary' : `Question ${k + 1}`) + state);
          if (k === i) d.setAttribute('aria-current', 'step'); else d.removeAttribute('aria-current');
        });
        const it = items[idx[i]];
        solB.hidden = !(i < idx.length && it && it.sol && (tried[i] || sc[i] != null));
      }
      function show(k) {
        i = k; solP.hidden = true; if (genP) genP.hidden = true;
        all.forEach((c, j) => { const on = j === i; c.classList.toggle('on', on); c.inert = !on; c.setAttribute('aria-hidden', String(!on)); });
        prev.disabled = i === 0;
        next.hidden = i === idx.length; next.textContent = i === idx.length - 1 ? 'Finish' : 'Next';
        cnt.textContent = i < idx.length ? `Question ${i + 1} of ${idx.length}` : '';
        if (i === idx.length) summary();
        paint();
      }
      prev.onclick = () => { if (i > 0) show(i - 1); };
      next.onclick = () => show(Math.min(idx.length, i + 1));
      dots.forEach((d, k) => (d.onclick = () => show(k)));
      solB.onclick = () => { solBody.innerHTML = items[idx[i]].sol; solP.hidden = false; typeset(solBody); solP.querySelector('.pz-x').focus(); };
      live.querySelector('.pz-x').onclick = () => { solP.hidden = true; solB.focus(); };
      const genP = live.querySelector('.pz-genp');
      const openGen = from => { solP.hidden = true; genP.hidden = false; genP.dataset.from = from || ''; fillGen(genP, opt); genP.querySelector('.pz-gcopy').focus(); };
      const closeGen = () => { genP.hidden = true; const b = genP.dataset.from === 'sum' ? sum.querySelector('.pz-ai') : live.querySelector('.pz-genb'); if (b) b.focus(); };
      if (genP) {
        live.querySelector('.pz-genb').onclick = () => openGen('bar');
        genP.querySelector('.pz-gx').onclick = closeGen;
        genP.addEventListener('keydown', e => { if (e.key === 'Escape') { e.stopPropagation(); closeGen(); } });
        genP.querySelectorAll('select').forEach(s => (s.onchange = () => fillGen(genP, opt)));
        genP.querySelector('.pz-gcopy').onclick = () => copyGen(genP);
      }
      solP.addEventListener('keydown', e => { if (e.key === 'Escape') { e.stopPropagation(); solP.hidden = true; solB.focus(); } });
      function summary() {
        const tot = idx.reduce((s, _, k) => s + (sc[k] || 0), 0), missed = idx.filter((_, k) => (sc[k] || 0) < 1);
        const mark = k => (sc[k] === 1 ? '<span class="pz-m r">✓</span>' : sc[k] > 0 ? '<span class="pz-m h">½</span>' : sc[k] === 0 ? '<span class="pz-m w">✗</span>' : '<span class="pz-m">–</span>');
        sum.innerHTML = `<div class="pz-score"><b>${String(+tot.toFixed(1))}</b> of ${idx.length}</div><p class="pz-note">Full credit on the first try, half after a retry. This is a self-check: nothing is sent anywhere.</p>
          <ul class="pz-slist${idx.length >= 8 ? ' two' : ''}">${idx.map((n, k) => `<li><button type="button" data-go="${k}">${mark(k)}<span>${items[n].short}</span></button></li>`).join('')}</ul>
          <div class="pz-row">${missed.length ? `<button type="button" class="btn primary pz-retry">Retry the ${missed.length === 1 ? 'one' : missed.length} I missed</button>` : ''}<button type="button" class="btn pz-again">Start over</button>${opt.gen ? '<button type="button" class="btn pz-ai">Make new problems with your own chatbot</button>' : ''}${opt.reviewHref ? `<a class="btn" href="${opt.reviewHref}">${esc(opt.reviewLabel || 'Mixed review')}</a>` : ''}</div>`;
        typeset(sum);
        sum.querySelectorAll('[data-go]').forEach(b => (b.onclick = () => show(+b.dataset.go)));
        const r = sum.querySelector('.pz-retry'); if (r) r.onclick = () => run(missed);
        sum.querySelector('.pz-again').onclick = () => run(items.map((_, k) => k));
        const ai = sum.querySelector('.pz-ai'); if (ai) ai.onclick = () => openGen('sum');
        if (opt.onFinish && Object.keys(sc).length === idx.length) opt.onFinish(tot, idx.length);
      }
      lockCards = () => {
        if (!cards.offsetParent) return;
        cards.style.height = '';
        const em = parseFloat(getComputedStyle(cards).fontSize) || 16;
        cards.style.height = Math.ceil(cards.offsetHeight + 3 * em) + 'px';
      };
      show(0);
      lockCards();
      typeset(live).then(() => lockCards());
    }
    run(items.map((_, k) => k));
    return { redraw: () => lockCards() };
  }

  /* ---------------- "make new problems with your own chatbot" ----------------
     A prompt built from this section (goals, subsections, take-aways, two of its questions as examples of the style,
     and a link to the section's notes), to paste into whatever chatbot the student uses. Nothing is sent from here. */
  const SITE = 'https://sabit-ekin.github.io/ml-to-genai/';
  function genPanelHTML() {
    const u = ++uid;
    const sel = (id, label, opts) => `<label class="pz-gopt" for="pzg${id}${u}"><span>${label}</span><select id="pzg${id}${u}" data-k="${id}">${opts.map(([v, t]) => `<option value="${v}">${t}</option>`).join('')}</select></label>`;
    return `<div class="pz-genp" hidden role="region" aria-label="Make new problems with your own chatbot"><div class="pz-solh"><b>Make new problems with your own chatbot</b><button type="button" class="pz-x pz-gx">Close</button></div>
      <div class="pz-gbody">
        <ol class="pz-gsteps">
          <li>Pick what you want below. The prompt under the choices updates as you change them.</li>
          <li>Press <b>Copy the prompt</b>, open the chatbot you use (ChatGPT, Claude, Gemini, Microsoft Copilot or another), start a new chat, paste it and send.</li>
          <li>Answer each problem in the chat. Type <b>hint</b>, <b>solution</b>, <b>easier</b>, <b>harder</b> or <b>next</b> whenever you like.</li>
          <li>At the end, ask for a summary of what to review, then come back to those subsections here.</li>
        </ol>
        <div class="pz-gopts">${sel('n', 'How many', [['5', '5 problems'], ['10', '10 problems'], ['3', '3 problems']])}${sel('kind', 'What kind', [['mix', 'A mix of types'], ['concept', 'Concept questions'], ['calc', 'Calculations by hand'], ['code', 'Python coding']])}${sel('level', 'Level', [['mix', 'Easy to hard'], ['easy', 'Easier'], ['hard', 'Harder, exam style']])}${sel('mode', 'How', [['one', 'One at a time, with feedback'], ['all', 'All at once, answers at the end']])}</div>
        <textarea class="pz-gtext" rows="9" spellcheck="false" aria-label="The prompt (you can edit it before copying)"></textarea>
        <div class="pz-grow"><button type="button" class="btn primary pz-gcopy">Copy the prompt</button><span class="pz-gfb" aria-live="polite"></span></div>
        <p class="pz-gnote">Chatbots make mistakes, most often in arithmetic and in details of notation. Check anything that surprises you against this section, and ask the chatbot to verify numbers with Python if it can run code. Do not paste graded homework or anything personal.</p>
      </div></div>`;
  }
  function genPrompt(g, o) {
    const n = +o.n || 5;
    const kind = { mix: 'Use a mix of types: multiple choice with four options, true or false with a reason, short calculations with small round numbers, putting steps in the right order, finding the mistake in a short argument or piece of code, and short explanations.', concept: 'Make them concept questions: multiple choice with four options, true or false with a reason, and "explain in two sentences" questions. No long calculations.', calc: 'Make them calculations to do by hand, with small round numbers, each with a step-by-step worked solution.', code: 'Make them short Python tasks: write, complete or debug a function of at most 15 lines. Use only NumPy, matplotlib, SciPy and scikit-learn, and give a few test inputs with the expected outputs.' }[o.kind] || '';
    const level = { mix: 'Go from easy to hard.', easy: 'Keep them at the level of a first reading of the section.', hard: 'Make them harder, at the level of a graduate exam: combine two ideas, or apply one to a new situation.' }[o.level] || '';
    const mode = o.mode === 'all'
      ? `Show all ${n} problems first, numbered. Then, under a heading "Answers", give the answer to each with a short worked solution, so I can try them before I look.`
      : 'Give me one problem at a time and wait for my answer. Do not show the answer before I try. After my answer, say what is right, what is missing and why, then give a short worked solution. If I type "hint", give a hint only. If I type "easier" or "harder", adjust the next problem. If I type "next", move on.';
    const list = (h, a) => (a && a.length ? `\n${h}\n` + a.map(s => '- ' + s).join('\n') + '\n' : '');
    return `You are my tutor for one section of a graduate course, "From Classical Machine Learning to Modern (Generative) AI" (ENTC 689, Texas A&M University). Make me a new set of ${n} practice problems on this section only.\n\n`
      + `Section: ${g.section}\n`
      + (g.url ? `The notes for this section (open them if you can read web pages, and use them as your source): ${g.url}\n` : '')
      + `The whole course: ${SITE}\n`
      + list('What the section sets out to teach:', g.goals)
      + list('Its subsections:', g.subs)
      + list('Its key take-aways:', g.takeaways)
      + (g.examples.length ? '\nTwo of the course\'s own practice questions, to show the style and level (do not repeat them):\n' + g.examples.map((e, k) => `${k + 1}. ${e}`).join('\n') + '\n' : '')
      + `\nRules:\n- Stay inside the topics above, and use the section's notation and terms. Spell out every acronym the first time.\n- ${kind}\n- ${level}\n- Work out every numerical answer step by step before you show the problem, and check it twice; if you can run Python, check it there.\n- Write math in plain text or as LaTeX between $ signs.\n- ${mode}\n- At the end, tell me which idea I should review again and which subsection it comes from.`;
  }
  function fillGen(p, opt) {
    const o = {}; p.querySelectorAll('select').forEach(s => (o[s.dataset.k] = s.value));
    p.querySelector('.pz-gtext').value = genPrompt(opt.gen, o);
    p.querySelector('.pz-gfb').textContent = '';
  }
  async function copyGen(p) {
    const ta = p.querySelector('.pz-gtext'), fb = p.querySelector('.pz-gfb');
    try { await navigator.clipboard.writeText(ta.value); fb.innerHTML = '<b class="pz-ok">Copied.</b> Now paste it into a new chat.'; }
    catch (e) { ta.focus(); ta.select(); fb.textContent = 'Copying was blocked: the prompt is selected, so press Ctrl+C (Cmd+C on a Mac).'; }
  }

  /* ---------------- the widget ---------------- */
  W.practice = function (el) {
    const items = [...el.querySelectorAll(':scope > .pq')].map(parse);
    const unit = el.closest('.unit');
    const chapEl = unit && unit.parentElement;
    // the section's take-aways, read before MathJax typesets them (TeX stays readable in the prompt)
    const tk = chapEl && [...chapEl.querySelectorAll(':scope > .unit')].find(u => /^take-?aways$/i.test((u.dataset.title || '').trim()));
    const takeaways = tk ? [...tk.querySelectorAll('li')].filter(li => !li.closest('.speaker')).map(li => li.textContent.replace(/\s+/g, ' ').trim()).filter(Boolean) : [];
    const m = location.hash.match(/^#lecture-(\d+)-(\d+)/), pid = m ? `${m[1]}.${m[2]}` : '';
    const head = chapEl && chapEl.querySelector('.unit.section-head h2');
    const secTitle = head ? head.textContent.replace(/^\s*[\d.]+\s*/, '').trim() : '';
    const plan = window.COURSE_PLAN, ch = m ? +m[1] : 0;
    const pi = plan && plan.parts ? plan.parts.findIndex(p => p.chapters.includes(ch)) : -1;
    // what the chatbot prompt needs, read now while the TeX is still plain text
    const txt = n => n.textContent.replace(/\s+/g, ' ').trim();
    const goals = chapEl ? [...chapEl.querySelectorAll('.unit.section-head .goals li')].map(txt).filter(Boolean) : [];
    const subs = chapEl ? [...chapEl.querySelectorAll(':scope > .unit')].filter(u => !u.matches('.section-head, .practice, .py') && !/^(the section at a glance|check your understanding|take-?aways)/i.test((u.dataset.title || '').trim()))
      .map(u => { const h = u.querySelector('h3.sub'); return h ? txt(h).replace(/^[\d.]+\s*/, '').replace(/^(simulation|animation|playground|explainer)\s*:\s*/i, '') : ''; })
      .filter(t => t && !/^(predict\b|check your understanding|take-?aways|the section at a glance)/i.test(t)) : [];
    const plain = h => { const d = document.createElement('div'); d.innerHTML = h || ''; return txt(d); };
    const examples = items.filter(it => /^(choice|num|tf|twotier)$/.test(it.type)).slice(0, 2).map(it => plain(it.stem) + (it.type === 'choice' ? ' ' + it.opts.map((o, k) => `(${LET[k]}) ${plain(o.html)}`).join(' ') : it.type === 'tf' ? ' (True or false?)' : ''));
    const chp = plan && plan.chapters ? plan.chapters.find(c => c.n === ch) : null, sp = chp && m ? chp.sections[+m[2] - 1] : null;
    const gen = pid ? { section: `${pid} ${secTitle}`, url: sp && sp.file ? SITE + sp.file : '', goals, subs, takeaways: takeaways.filter(t => !/^next( section)?\s*:/i.test(t)), examples } : null;
    const api = build(el, items, {
      title: (pid ? pid + ' ' : '') + (secTitle || 'Practice') + ` · ${items.length} questions`, key: pid || 'p', section: (pid ? pid + ' ' : '') + secTitle, takeaways, gen,
      reviewHref: pi >= 0 ? `#review-${pi + 1}` : '', reviewLabel: pi >= 0 ? `Mixed review: ${plan.parts[pi].title}` : '',
      onFinish: () => { if (pid && window.Progress) Progress.mark('practice', pid); }
    });
    let t = 0;
    const onResize = () => { clearTimeout(t); t = setTimeout(api.redraw, 150); };
    window.addEventListener('resize', onResize);
    return { redraw: api.redraw, onSlide: api.redraw, destroy() { window.removeEventListener('resize', onResize); } };
  };

  window.Practice = { parse, build, typeset, shuffle, parseNum };
})();
