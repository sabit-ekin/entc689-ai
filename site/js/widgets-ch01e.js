/* Chapter 1 simulations (section 1.13, AI policy and law).
   c1lawtier  Playground: place an AI system in the risk tiers of the EU AI Act (a teaching simplification)
   c1lawlic   Playground: "can I use it?" for one license, one plan and one action (a teaching simplification)
   Contract: Widgets.NAME(el, ctx) -> { redraw(), onSlide?(), destroy?() }
   Pure logic lives in W.c1lawlib so it can be tested with node. The rules follow Regulation (EU) 2024/1689 as
   amended by Regulation (EU) 2026/1744 (the Digital Omnibus on AI), as checked in December 2026, and the license
   texts named in Section 1.13. Neither widget reads the clock: dates are written in, not computed. */
(function () {
  'use strict';
  const root = typeof window !== 'undefined' ? window : globalThis;
  const W = (root.Widgets = root.Widgets || {});

  /* ---------------- risk tiers of the EU AI Act ---------------- */
  // Flags describing one AI system (all false = an ordinary system placed on the EU market).
  //   scope: 'eu' (placed on the market or used in the EU), 'research' (only for scientific research and development),
  //          'military' (only for military, defence or national security purposes)
  //   ban:   uses a practice listed in Article 5
  //   a1:    safety component of a product under the Annex I laws that needs a third-party conformity assessment
  //   a3:    intended use is in one of the eight Annex III areas
  //   narrow: only a narrow procedural or preparatory task that does not materially influence the decision (Art. 6(3))
  //   prof:  profiles natural persons
  //   chat:  interacts directly with people;  gen: generates synthetic images, audio, video or text
  const TIERS = ['outside', 'prohibited', 'high', 'transparency', 'minimal'];
  const TIER_NAME = { outside: 'Outside the Act', prohibited: 'Prohibited', high: 'High risk', transparency: 'Transparency duties', minimal: 'Minimal risk' };
  function classify(f) {
    const r = [], extra = [];
    if (f.scope === 'research') return { tier: 'outside', reasons: ['Developed and put into service only for scientific research and development: the Act does not apply (Article 2(6)). Placing it on the market would bring it back in.'], extra };
    if (f.scope === 'military') return { tier: 'outside', reasons: ['Used only for military, defence or national-security purposes: excluded (Article 2(3)).'], extra };
    if (f.ban) return { tier: 'prohibited', reasons: ['The practice is banned outright (Article 5), since 2 February 2025. No amount of documentation makes it allowed.'], extra };
    let tier = 'minimal';
    if (f.a1) { tier = 'high'; r.push('Safety component of a regulated product that needs a third-party conformity assessment: high risk under Article 6(1) and Annex I. These duties apply from 2 August 2028.'); }
    if (f.a3) {
      if (f.prof) { tier = 'high'; r.push('Annex III area and it profiles people: always high risk (Article 6(3), last subparagraph). These duties apply from 2 December 2027.'); }
      else if (f.narrow) r.push('Annex III area, but only a narrow or preparatory task that does not materially influence the decision: it may fall outside high risk (Article 6(3)). The provider must document that assessment (Article 6(4)).');
      else { tier = 'high'; r.push('Intended use in an Annex III area (such as hiring, education, credit or essential services): high risk under Article 6(2). These duties apply from 2 December 2027.'); }
    }
    if (f.chat) extra.push('It talks directly with people, so they must be told they are dealing with an AI system, unless that is obvious to a reasonably well-informed person (Article 50(1)).');
    if (f.gen) extra.push('It generates synthetic content, so its outputs must be marked as artificially generated in a machine-readable way, unless it only assists standard editing or does not substantially alter the input (Article 50(2)); deployers must disclose deep fakes (Article 50(4)).');
    if (tier === 'minimal' && extra.length) tier = 'transparency';
    if (tier === 'minimal' && !r.length) r.push('None of the listed uses applies: no specific duties under the Act. Voluntary codes of conduct are encouraged (Article 95).');
    if (tier === 'high') r.push('Provider: risk management, data governance, technical documentation, logging, human oversight, accuracy and robustness, conformity assessment, registration. Deployer: use it as instructed, assign human oversight, monitor it, keep logs (Article 26).');
    return { tier, reasons: r, extra };
  }
  // Use cases with the flags a provider would most likely tick. Each is a simplification of one real kind of system.
  const CASES = [
    { k: 'spam', t: 'Spam filter for an email service', f: {} },
    { k: 'maint', t: 'Predicting when a factory pump needs service', f: {} },
    { k: 'fraud', t: 'Flagging card fraud at a bank', f: {}, note: 'Annex III point 5(b) covers credit scoring but explicitly leaves out systems that detect financial fraud.' },
    { k: 'bot', t: 'Customer-service chatbot', f: { chat: true } },
    { k: 'img', t: 'Text-to-image generator app', f: { gen: true } },
    { k: 'cv', t: 'Ranking job applications for a recruiter', f: { a3: true, prof: true } },
    { k: 'credit', t: 'Credit scoring of loan applicants', f: { a3: true, prof: true } },
    { k: 'exam', t: 'Grading students’ written exams', f: { a3: true } },
    { k: 'dedup', t: 'Removing duplicate job applications before a human reads them', f: { a3: true, narrow: true } },
    { k: 'lift', t: 'AI safety component in a lift', f: { a1: true } },
    { k: 'emo', t: 'Webcam emotion recognition of employees at work', f: { ban: true } },
    { k: 'score', t: 'Social scoring of citizens by a public authority', f: { ban: true } },
    { k: 'lab', t: 'Research prototype in a university lab, never sold', f: { scope: 'research' } }
  ];

  /* ---------------- can I use it? ---------------- */
  // One entry per license: for each plan (course, research, product) and action (use, change, share),
  // a verdict 'y' (yes), 'c' (yes, with conditions) or 'n' (no or ask first), and the conditions in words.
  // Plans: course = a course project shared with the instructor; research = open research, published with code;
  // product = a commercial product. Actions: use it as is; change it (modify, fine-tune, adapt); share or ship
  // the result (distribute copies, publish, sell).
  const PLANS = ['Course project', 'Open research', 'Commercial product'];
  const ACTS = ['Use it as is', 'Change or fine-tune', 'Share or ship it'];
  const ALL = (v, d) => [0, 1, 2].map(() => [0, 1, 2].map(() => ({ v, d })));
  function grid(fn) { return [0, 1, 2].map(p => [0, 1, 2].map(a => fn(p, a))); }
  const LIC = {
    'code-mit': { kind: 'Code', name: 'MIT', spdx: 'MIT',
      g: grid((p, a) => a < 2 ? { v: 'y', d: 'Allowed for any purpose.' } : { v: 'c', d: 'Keep the copyright and license notice with every copy.' }) },
    'code-apache': { kind: 'Code', name: 'Apache 2.0', spdx: 'Apache-2.0',
      g: grid((p, a) => a < 2 ? { v: 'y', d: 'Allowed for any purpose, with a patent grant from the contributors.' } : { v: 'c', d: 'Include the license and any NOTICE file, and mark the files you changed.' }) },
    'code-gpl': { kind: 'Code', name: 'GPL-3.0', spdx: 'GPL-3.0-only',
      g: grid((p, a) => a < 2 ? { v: 'y', d: p === 2 ? 'Allowed, including inside a company, as long as you do not distribute the program.' : 'Allowed for any purpose.' }
        : { v: 'c', d: p === 2 ? 'You may sell it, but the whole program you distribute must be released with its source under GPL-3.0 (copyleft).' : 'Release your program’s source under GPL-3.0 when you distribute it (copyleft).' }) },
    'code-none': { kind: 'Code', name: 'No license', spdx: 'none',
      g: ALL('n', 'No license means the author keeps all rights. You may read it (and fork it on GitHub), but ask the author before you copy it.') },
    'data-cc0': { kind: 'Data', name: 'CC0', spdx: 'CC0-1.0',
      g: ALL('y', 'A public-domain dedication: no conditions. Citing the source is still good practice, and required in course work.') },
    'data-by': { kind: 'Data', name: 'CC BY 4.0', spdx: 'CC-BY-4.0',
      g: grid((p, a) => a < 2 ? { v: 'y', d: 'Allowed for any purpose, including commercial.' } : { v: 'c', d: 'Credit the creator, link the license and say what you changed.' }) },
    'data-bysa': { kind: 'Data', name: 'CC BY-SA 4.0', spdx: 'CC-BY-SA-4.0',
      g: grid((p, a) => a < 2 ? { v: 'y', d: 'Allowed for any purpose, including commercial.' } : { v: 'c', d: 'Credit the creator, and share adapted data under the same or a compatible license (ShareAlike). Whether a trained model counts as an adaptation of its data is unsettled.' }) },
    'data-bync': { kind: 'Data', name: 'CC BY-NC 4.0', spdx: 'CC-BY-NC-4.0',
      g: grid((p, a) => p === 2 ? { v: 'n', d: 'NonCommercial: commercial use needs the rights holder’s permission. Whether the license reaches a model trained on the data is unsettled; the safe project rule is not to ship such a model.' }
        : (a < 2 ? { v: 'y', d: 'Allowed for noncommercial purposes.' } : { v: 'c', d: 'Credit the creator, keep it noncommercial, link the license.' })) },
    'data-bynd': { kind: 'Data', name: 'CC BY-ND 4.0', spdx: 'CC-BY-ND-4.0',
      g: grid((p, a) => a === 0 ? { v: 'y', d: 'Allowed for any purpose, including commercial.' }
        : a === 1 ? { v: 'c', d: 'You may adapt it for your own private use, but you may not share the adapted version.' }
        : { v: 'c', d: 'Share only unchanged copies, with credit. Adapted versions may not be shared.' }) },
    'model-apache': { kind: 'Model', name: 'Apache 2.0 weights', spdx: 'Apache-2.0',
      g: grid((p, a) => a < 2 ? { v: 'y', d: 'Allowed for any purpose, including commercial and fine-tuning.' } : { v: 'c', d: 'Include the license and any NOTICE file, and mark what you changed.' }) },
    'model-rail': { kind: 'Model', name: 'OpenRAIL-M', spdx: 'creativeml-openrail-m (Hugging Face tag)',
      g: grid((p, a) => a === 0 ? { v: 'c', d: 'Royalty-free, with no noncommercial clause, but only for uses outside the license’s list of restricted uses.' }
        : a === 1 ? { v: 'c', d: 'Fine-tuned versions carry the same use restrictions.' }
        : { v: 'c', d: 'Pass the use restrictions on as an enforceable part of your own terms, and give recipients a copy of the license.' }) },
    'model-llama': { kind: 'Model', name: 'Llama 3.1 Community License', spdx: 'llama3.1 (Hugging Face tag)',
      g: grid((p, a) => a === 0 ? { v: 'c', d: p === 2 ? 'Allowed under the Acceptable Use Policy; a company whose products had more than 700 million monthly active users in the month before the release date must request a license from Meta.' : 'Allowed under the Acceptable Use Policy.' }
        : a === 1 ? { v: 'c', d: 'Allowed; a fine-tuned model you distribute must have a name that begins with “Llama”.' }
        : { v: 'c', d: 'Include a copy of the agreement and its attribution notice, and display “Built with Llama”.' + (p === 2 ? ' The 700-million-user limit applies.' : '') }) },
    'model-nc': { kind: 'Model', name: 'Research-only license', spdx: 'varies',
      g: grid((p, a) => p === 2 ? { v: 'n', d: 'Noncommercial research only: no product without a separate license from the maker.' }
        : { v: 'c', d: 'Allowed for noncommercial research, under the license’s conditions (read them: some forbid redistributing the weights).' }) }
  };
  const LIC_KEYS = Object.keys(LIC);
  function verdict(key, plan, act) { return LIC[key].g[plan][act]; }
  // Count the cells of one license's 3 x 3 grid by verdict, e.g. { y: 6, c: 3, n: 0 }.
  function tally(key) { const t = { y: 0, c: 0, n: 0 }; LIC[key].g.forEach(row => row.forEach(c => { t[c.v]++; })); return t; }

  W.c1lawlib = { TIERS, TIER_NAME, classify, CASES, PLANS, ACTS, LIC, LIC_KEYS, verdict, tally };
  if (typeof document === 'undefined') return;

  /* ---------------- shared DOM helpers ---------------- */
  let uid = 0;
  const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  if (!document.getElementById('c1law-style')) {
    const st = document.createElement('style'); st.id = 'c1law-style';
    st.textContent = `
.c1law-svg { width: 100%; display: block; }
html.slides .c1law-svg { max-height: 15em; }
.c1law-svg text { font: 600 12.5px var(--ui); fill: var(--ink); }
.c1law-svg text.sm { font: 500 11px var(--ui); fill: var(--ink-2); }
.c1law-svg .pf { fill: var(--ps); stroke: var(--pc); }
.c1law-svg text.pt { fill: var(--pc); }
.c1law-svg .tier { stroke-width: 1.5; transition: opacity .2s; }
.c1law-svg .tier.off { opacity: .28; }
.c1law-svg .ring { fill: none; stroke: var(--ink); stroke-width: 3; }
.c1law-sel { font: 600 .82em var(--ui); padding: .3em .4em; border-radius: 6px; border: 1px solid var(--line); background: var(--surface); color: var(--ink); width: 100%; margin: .1em 0 .4em; }
.c1law-chks { display: grid; gap: .22em; margin: .2em 0 .3em; }
.c1law-chks .chk { font-size: .76em; font-weight: 500; align-items: flex-start; line-height: 1.3; }
.c1law-chks .chk input { margin-top: .15em; }
html.slides .c1law-chks .chk { font-size: .7em; }
.c1law-msg { font: 400 .82em/1.42 var(--ui); color: var(--ink); background: var(--sunk); border-radius: 8px; padding: .45em .65em; height: 9.6em; overflow: auto; }
.c1law-msg p { margin: 0 0 .35em; }
.c1law-msg b { color: var(--p-blue); }
html.slides .c1law-msg { height: 6.4em; font-size: .74em; }
.bench .c1law-msg p, html.slides .unit .bench .c1law-msg p { font: inherit; color: inherit; margin: 0 0 .35em; }
.bench .c1law-msg p.c1law-note, html.slides .unit .bench .c1law-msg p.c1law-note { font: 500 .72em/1.35 var(--ui); color: var(--ink-2); margin-top: .35em; }
.c1law-seg { display: inline-flex; flex-wrap: wrap; border: 1px solid var(--line); border-radius: 8px; overflow: hidden; margin: .1em 0 .45em; }
.c1law-seg button { font: 600 .76em var(--ui); padding: .34em .55em; border: 0; border-right: 1px solid var(--line); background: var(--surface); color: var(--ink); cursor: pointer; }
.c1law-seg button:last-child { border-right: 0; }
.c1law-seg button.on { background: var(--p-blue); color: var(--surface); }
.c1law-lbl { font: 700 .72em var(--ui); color: var(--ink-2); letter-spacing: .02em; }
.c1law-badge { display: inline-block; font: 700 .9em var(--ui); padding: .22em .7em; border-radius: 999px; margin-bottom: .3em; }
.c1law-badge.y { background: var(--p-green-soft); color: var(--p-green); border: 1.5px solid var(--p-green); }
.c1law-badge.c { background: var(--p-gold-soft); color: var(--p-gold); border: 1.5px solid var(--p-gold); }
.c1law-badge.n { background: var(--p-rose-soft); color: var(--p-rose); border: 1.5px solid var(--p-rose); }
.c1law-svg rect.y { fill: var(--p-green-soft); stroke: var(--p-green); }
.c1law-svg rect.c { fill: var(--p-gold-soft); stroke: var(--p-gold); }
.c1law-svg rect.n { fill: var(--p-rose-soft); stroke: var(--p-rose); }
.c1law-svg text.y { fill: var(--p-green); } .c1law-svg text.c { fill: var(--p-gold); } .c1law-svg text.n { fill: var(--p-rose); }`;
    document.head.appendChild(st);
  }

  /* ====================================================================
     c1lawtier: which tier of a risk-based law?
     ==================================================================== */
  const FLAGS = [
    ['ban', 'Uses a banned practice (social scoring, harmful manipulation, emotion recognition at work or school, untargeted face scraping, …)'],
    ['a1', 'Safety component of a regulated product that needs a third-party check (lift, toy, medical device, …)'],
    ['a3', 'Used in an Annex III area to decide about people (hiring, education, credit, essential services, …)'],
    ['narrow', 'Only a narrow or preparatory task that does not materially influence the decision'],
    ['prof', 'Profiles people (judges work performance, reliability, behavior, …)'],
    ['chat', 'Talks directly with people'],
    ['gen', 'Generates synthetic images, audio, video or text']
  ];
  const TIER_COL = { prohibited: 'p-rose', high: 'p-orange', transparency: 'p-gold', minimal: 'p-green', outside: 'p-slate' };
  W.c1lawtier = function (el) {
    const L = W.c1lawlib, id = 'c1law-' + (++uid);
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Classify an AI system')}</b><span class="mini">EU AI Act as amended in 2026; a teaching simplification</span></div>
      <div class="bench-b">
        <div>
          <svg class="c1law-svg" viewBox="0 0 440 250" role="img" aria-label="The four risk tiers as a pyramid, with a box for systems outside the Act; the tier of the chosen system is highlighted"></svg>
          <div class="c1law-msg" aria-live="polite"></div>
        </div>
        <div class="panel">
          <label class="c1law-lbl" for="${id}-case">Use case</label>
          <select class="c1law-sel" id="${id}-case">${L.CASES.map((c, i) => `<option value="${i}">${esc(c.t)}</option>`).join('')}</select>
          <label class="c1law-lbl" for="${id}-scope">Scope</label>
          <select class="c1law-sel" id="${id}-scope"><option value="eu">Placed on the market or used in the EU</option><option value="research">Only for scientific research and development</option><option value="military">Only for military or defence purposes</option></select>
          <div class="c1law-chks">${FLAGS.map(([k, t]) => `<label class="chk"><input type="checkbox" data-f="${k}" id="${id}-${k}"><span>${esc(t)}</span></label>`).join('')}</div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s), svg = $('svg'), selC = $('#' + id + '-case'), selS = $('#' + id + '-scope');
    const boxes = [...el.querySelectorAll('[data-f]')];
    let note = L.CASES[0].note || '';
    function flags() { const f = { scope: selS.value }; boxes.forEach(b => { f[b.dataset.f] = b.checked; }); return f; }
    function loadCase(i) {
      const c = L.CASES[i];
      boxes.forEach(b => { b.checked = !!c.f[b.dataset.f]; });
      selS.value = c.f.scope || 'eu'; note = c.note || '';
      render();
    }
    function pyramid(tier) {
      // four bands of a pyramid, top (prohibited) to bottom (minimal), and a side box for "outside the Act"
      const bands = [['prohibited', 'Prohibited', 'banned practices'], ['high', 'High risk', 'strict duties'], ['transparency', 'Transparency', 'tell people, label content'], ['minimal', 'Minimal risk', 'no specific duties']];
      const top = 14, h = 54, cx = 170, half = y => 34 + (y - top) * 0.56;
      let s = '';
      bands.forEach(([k, name, sub], i) => {
        const y0 = top + i * h, y1 = y0 + h - 4, a = half(y0), b = half(y1), on = tier === k;
        s += `<g class="${TIER_COL[k]}"><path class="tier pf ${on ? '' : 'off'}" d="M${cx - a},${y0} L${cx + a},${y0} L${cx + b},${y1} L${cx - b},${y1} Z"/>` +
          (on ? `<path class="ring" d="M${cx - a},${y0} L${cx + a},${y0} L${cx + b},${y1} L${cx - b},${y1} Z"/>` : '') +
          `<text class="pt" x="${cx}" y="${y0 + 24}" text-anchor="middle" style="opacity:${on ? 1 : .55}">${name}</text>` +
          `<text class="sm" x="${cx}" y="${y0 + 40}" text-anchor="middle" style="opacity:${on ? 1 : .6}">${sub}</text></g>`;
      });
      const on = tier === 'outside';
      s += `<g class="p-slate"><rect class="tier pf ${on ? '' : 'off'}" x="336" y="96" width="96" height="70" rx="8"/>` + (on ? `<rect class="ring" x="336" y="96" width="96" height="70" rx="8"/>` : '') +
        `<text class="pt" x="384" y="124" text-anchor="middle" style="opacity:${on ? 1 : .55}">Outside</text><text class="sm" x="384" y="142" text-anchor="middle" style="opacity:${on ? 1 : .6}">the Act</text></g>`;
      return s;
    }
    function render() {
      const f = flags(), r = L.classify(f);
      boxes.forEach(b => { if (b.dataset.f === 'narrow' || b.dataset.f === 'prof') b.disabled = !f.a3; });
      svg.innerHTML = pyramid(r.tier);
      const extra = r.tier === 'transparency' ? [] : r.extra;
      const head = r.tier === 'transparency' ? r.extra : r.reasons;
      const rest = r.tier === 'transparency' ? r.reasons.filter(t => /Annex III/.test(t)) : [];
      $('.c1law-msg').innerHTML = `<p><b>${L.TIER_NAME[r.tier]}.</b> ${head.map(esc).join(' ')}</p>` +
        rest.map(t => `<p>${esc(t)}</p>`).join('') +
        (extra.length ? `<p><b>Also:</b> ${extra.map(esc).join(' ')}</p>` : '') +
        (note ? `<p>${esc(note)}</p>` : '');
    }
    selC.onchange = () => loadCase(+selC.value);
    selS.onchange = () => { note = ''; render(); };
    boxes.forEach(b => { b.onchange = () => { note = ''; render(); }; });
    loadCase(0);
    return { redraw() {}, onSlide() {}, destroy() {} };
  };

  /* ====================================================================
     c1lawlic: can I use it?
     ==================================================================== */
  W.c1lawlic = function (el) {
    const L = W.c1lawlib, id = 'c1law-' + (++uid);
    const groups = ['Code', 'Data', 'Model'];
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Can I use it?')}</b><span class="mini">one license, one plan, one action; a teaching simplification: read the real license</span></div>
      <div class="bench-b">
        <div>
          <svg class="c1law-svg" viewBox="0 0 440 258" role="img" aria-label="A three by three grid for the chosen license: plans down, actions across, each cell green for yes, gold for yes with conditions, rose for no or ask first"></svg>
        </div>
        <div class="panel">
          <label class="c1law-lbl" for="${id}-lic">License of the code, data or model</label>
          <select class="c1law-sel" id="${id}-lic">${groups.map(g => `<optgroup label="${g}">${L.LIC_KEYS.filter(k => L.LIC[k].kind === g).map(k => `<option value="${k}">${esc(g + ': ' + L.LIC[k].name)}</option>`).join('')}</optgroup>`).join('')}</select>
          <div class="c1law-lbl">Your plan</div>
          <div class="c1law-seg" role="group" aria-label="Plan">${L.PLANS.map((p, i) => `<button type="button" data-p="${i}">${p}</button>`).join('')}</div>
          <div class="c1law-lbl">What you do with it</div>
          <div class="c1law-seg" role="group" aria-label="Action">${L.ACTS.map((a, i) => `<button type="button" data-a="${i}">${a}</button>`).join('')}</div>
          <div class="c1law-msg" aria-live="polite"></div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s), svg = $('svg'), sel = $('#' + id + '-lic');
    let plan = 2, act = 2;
    const WORD = { y: 'Yes', c: 'Yes, if you…', n: 'No, or ask first' };
    function render() {
      const key = sel.value, lic = L.LIC[key], v = L.verdict(key, plan, act);
      el.querySelectorAll('[data-p]').forEach(b => b.classList.toggle('on', +b.dataset.p === plan));
      el.querySelectorAll('[data-a]').forEach(b => b.classList.toggle('on', +b.dataset.a === act));
      const X0 = 128, Y0 = 46, cw = 100, ch = 62;
      let s = `<text x="10" y="22">${esc(lic.name)}</text><text class="sm" x="430" y="22" text-anchor="end">identifier: ${esc(lic.spdx)}</text>`;
      L.ACTS.forEach((a, j) => { s += `<text class="sm" x="${X0 + j * cw + cw / 2}" y="${Y0 - 8}" text-anchor="middle">${esc(a)}</text>`; });
      L.PLANS.forEach((p, i) => {
        s += `<text class="sm" x="${X0 - 8}" y="${Y0 + i * ch + ch / 2 + 4}" text-anchor="end">${esc(p)}</text>`;
        L.ACTS.forEach((a, j) => {
          const c = lic.g[i][j], x = X0 + j * cw, y = Y0 + i * ch, on = i === plan && j === act;
          s += `<rect class="${c.v}" x="${x + 3}" y="${y + 3}" width="${cw - 6}" height="${ch - 6}" rx="7" style="stroke-width:${on ? 3.5 : 1.2}" data-c1law-cell="${i},${j}"/>` +
            `<text class="${c.v}" x="${x + cw / 2}" y="${y + ch / 2 + 5}" text-anchor="middle" style="pointer-events:none">${c.v === 'y' ? 'yes' : c.v === 'c' ? 'if…' : 'no / ask'}</text>`;
        });
      });
      const t = L.tally(key);
      s += `<text class="sm" x="10" y="${Y0 + 3 * ch + 18}">${t.y} yes · ${t.c} with conditions · ${t.n} no or ask first. Click a cell or use the buttons.</text>`;
      svg.innerHTML = s;
      svg.querySelectorAll('[data-c1law-cell]').forEach(r => { r.style.cursor = 'pointer'; r.onclick = () => { const [i, j] = r.dataset.c1lawCell.split(',').map(Number); plan = i; act = j; render(); }; });
      $('.c1law-msg').innerHTML = `<span class="c1law-badge ${v.v}">${WORD[v.v]}</span><p>${esc(v.d)}</p>` +
        `<p class="c1law-note">${esc(L.PLANS[plan])} · ${esc(L.ACTS[act].toLowerCase())}. In course work, also cite every source you used.</p>`;
    }
    sel.onchange = render;
    el.querySelectorAll('[data-p]').forEach(b => { b.onclick = () => { plan = +b.dataset.p; render(); }; });
    el.querySelectorAll('[data-a]').forEach(b => { b.onclick = () => { act = +b.dataset.a; render(); }; });
    sel.value = 'data-bync';
    render();
    return { redraw() {}, onSlide() {}, destroy() {} };
  };
})();
