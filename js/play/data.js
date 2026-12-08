/* Playgrounds: "Your data", the dialog every lab can share (window.PG.data). Uses data-algo.js (PGA.data).
   A lab calls PG.data.open({ host, title, samples, spec, current, onUse }) and gets back points it can draw.
   The table is read in the browser (FileReader); nothing is uploaded. "Remember" keeps it in localStorage.

     PG.data.open(o)          → shows the dialog. o.host = the lab body (the dialog inherits the lab's styles);
                                o.samples = [{ id, name, file, spec, about, cite }]; o.spec = the columns to start with;
                                o.current = { name, text, spec } to reopen what the lab shows; o.onUse(built, meta).
                                o.kind: 'class' (default), 'points' (no answer; groups optional) or 'target' (a number
                                to predict, drawn as the vertical axis); see PGA.data.build. o.maxClasses (3).
                                o.labels = { target, x }: the lab's own names for those two column pickers.
     PG.data.sample(s)        → fetches a sample's text
     PG.data.remember(slug, meta) / recall(slug) / forget(slug)
     PG.data.download(name, text)
     PG.data.dropTarget(el, onFile) → a file dropped on el (an overlay says what will happen)
*/
(function () {
  'use strict';
  const PG = window.PG, D = window.PGA.data, esc = PG.esc;
  const MAX_BYTES = 5e6;
  const api = (PG.data = {});

  if (!document.getElementById('pgd-style')) {
    const s = document.createElement('style'); s.id = 'pgd-style';
    s.textContent = `
.pgd{width:min(64em,calc(100vw - 1.5em));max-height:calc(100vh - 2em);padding:0;border:1px solid var(--line);border-radius:12px;background:var(--surface);color:var(--ink);font:15px/1.45 var(--ui);box-shadow:0 1.2em 3em rgba(0,0,0,.28)}
.pgd::backdrop{background:rgba(10,12,20,.45)}
.pgd-w{display:flex;flex-direction:column;max-height:calc(100vh - 2em)}
.pgd-h{display:flex;align-items:center;gap:.8em;padding:.7em 1em;border-bottom:1px solid var(--line)}
.pgd-h h2{margin:0;font:600 1.05em var(--head);letter-spacing:.06em;text-transform:uppercase}
.pgd-h .pgd-x{margin-left:auto}
.pgd-b{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.15fr);gap:1em;padding:1em;overflow:auto}
.pgd-col{display:flex;flex-direction:column;gap:.7em;min-width:0}
.pgd-st{margin:0;font:600 .74em var(--head);letter-spacing:.12em;text-transform:uppercase;color:var(--ink-2)}
.pgd-drop{border:2px dashed var(--line);border-radius:10px;padding:.8em;display:flex;flex-direction:column;gap:.55em;background:var(--sunk)}
.pgd-drop.on{border-color:var(--ink-blue);background:color-mix(in srgb,var(--ink-blue) 8%,var(--sunk))}
.pgd-drop p{margin:0;font-size:.85em;color:var(--ink-2)}
.pgd-ta{width:100%;min-height:7.5em;resize:vertical;font:12.5px/1.4 var(--mono);padding:.5em;border:1px solid var(--line);border-radius:6px;background:var(--surface);color:var(--ink);box-sizing:border-box}
.pgd-samples{display:flex;flex-direction:column;gap:.4em}
.pgd-sm{display:block;text-align:left;width:100%;border:1px solid var(--line);border-radius:8px;padding:.45em .65em;background:var(--surface);color:var(--ink);font:inherit;font-size:.86em;cursor:pointer}
.pgd-sm:hover,.pgd-sm[aria-pressed=true]{border-color:var(--ink-blue)}
.pgd-sm b{display:block;font-size:1.02em}
.pgd-sm span{color:var(--ink-2)}
.pgd-src{font-size:.85em;color:var(--ink-2);margin:0}
.pgd-src b{color:var(--ink)}
.pgd-roles{display:grid;grid-template-columns:1fr 1fr;gap:.55em .8em}
.pgd-roles .ctl{margin:0}
.pgd-roles select{width:100%}
.pgd-cls{display:flex;flex-wrap:wrap;gap:.3em .9em;font-size:.86em}
.pgd-prev{display:grid;grid-template-columns:minmax(0,13em) minmax(0,1fr);gap:.8em;align-items:start}
.pgd-cv{position:relative;aspect-ratio:1;border:1px solid var(--line);border-radius:8px;background:var(--surface)}
.pgd-cv canvas{position:absolute;inset:0;width:100%;height:100%}
.pgd-msg{margin:0;padding:0 0 0 1.1em;font-size:.83em;color:var(--ink-2);display:flex;flex-direction:column;gap:.25em}
.pgd-err{margin:0;padding:.5em .7em;border-radius:8px;font-size:.88em;background:color-mix(in srgb,var(--warn) 14%,var(--surface));border:1px solid var(--warn)}
.pgd-tw{overflow:auto;max-height:12.5em;border:1px solid var(--line);border-radius:8px}
.pgd-t{border-collapse:collapse;font:12px/1.3 var(--mono);white-space:nowrap}
.pgd-t th,.pgd-t td{padding:.25em .55em;border-bottom:1px solid var(--line);text-align:right}
.pgd-t th{position:sticky;top:0;background:var(--sunk);font:600 11.5px var(--ui);text-align:left;vertical-align:bottom}
.pgd-t th i{display:block;font:500 10.5px var(--ui);font-style:normal;color:var(--ink-2)}
.pgd-t .r-lab{background:color-mix(in srgb,var(--p-purple) 14%,transparent)}
.pgd-t .r-x{background:color-mix(in srgb,var(--p-blue) 14%,transparent)}
.pgd-t .r-y{background:color-mix(in srgb,var(--p-teal) 16%,transparent)}
.pgd-f{display:flex;align-items:center;gap:.8em;flex-wrap:wrap;padding:.7em 1em;border-top:1px solid var(--line)}
.pgd-f .pgd-priv{font-size:.82em;color:var(--ink-2);flex:1 1 18em}
.pgd-f .btns{margin:0}
.pgd-ov{position:absolute;inset:0;z-index:5;display:none;align-items:center;justify-content:center;background:color-mix(in srgb,var(--surface) 82%,transparent);border:2px dashed var(--ink-blue);border-radius:8px;font:600 1em var(--ui);color:var(--ink-blue);pointer-events:none}
.pgd-ov.on{display:flex}
@media (max-width:760px){.pgd-h .pg-note{display:none}.pgd-b{grid-template-columns:minmax(0,1fr)}.pgd-roles{grid-template-columns:minmax(0,1fr)}.pgd-prev{grid-template-columns:minmax(0,1fr)}.pgd-cv{max-width:16em}}`;
    document.head.appendChild(s);
  }

  /* ---------- small helpers ---------- */
  api.sample = s => fetch(s.file).then(r => { if (!r.ok) throw new Error('HTTP ' + r.status); return r.text(); });
  const KEY = slug => 'pg-data-' + slug;
  api.remember = (slug, meta) => { try { localStorage.setItem(KEY(slug), JSON.stringify(meta)); return true; } catch (e) { return false; } };
  api.recall = slug => { try { return JSON.parse(localStorage.getItem(KEY(slug)) || 'null'); } catch (e) { return null; } };
  api.forget = slug => { try { localStorage.removeItem(KEY(slug)); } catch (e) { /* private mode */ } };
  api.download = (name, text) => {
    const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([text], { type: 'text/csv' })); a.download = name;
    document.body.appendChild(a); a.click(); setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 500);
  };
  // read a File as text, refusing what is not a text table
  api.readFile = file => new Promise((res, rej) => {
    if (!file) return rej(new Error('No file.'));
    if (/\.(xlsx?|ods|numbers)$/i.test(file.name)) return rej(new Error(`“${file.name}” is a spreadsheet file. Save it as CSV first (File → Save As or Download → CSV), then open the CSV here.`));
    if (file.size > MAX_BYTES) return rej(new Error(`“${file.name}” is ${(file.size / 1e6).toFixed(1)} MB; the limit is ${MAX_BYTES / 1e6} MB, since every model refits in your browser.`));
    const fr = new FileReader();
    fr.onload = () => { const t = String(fr.result || ''); if (/\u0000/.test(t.slice(0, 2000))) rej(new Error(`“${file.name}” is not a text file. Use a .csv, .tsv or .txt table.`)); else res(t); };
    fr.onerror = () => rej(new Error('The file could not be read.'));
    fr.readAsText(file);
  });
  api.dropTarget = (el, onFile) => {
    const ov = document.createElement('div'); ov.className = 'pgd-ov'; ov.textContent = 'Drop the table to open it in Your data'; el.appendChild(ov);
    let n = 0;
    const hasFile = e => e.dataTransfer && [...(e.dataTransfer.types || [])].includes('Files');
    const enter = e => { if (!hasFile(e)) return; e.preventDefault(); n++; ov.classList.add('on'); };
    const over = e => { if (hasFile(e)) e.preventDefault(); };
    const leave = () => { n = Math.max(0, n - 1); if (!n) ov.classList.remove('on'); };
    const drop = e => { if (!hasFile(e)) return; e.preventDefault(); n = 0; ov.classList.remove('on'); const f = e.dataTransfer.files[0]; if (f) onFile(f); };
    el.addEventListener('dragenter', enter); el.addEventListener('dragover', over); el.addEventListener('dragleave', leave); el.addEventListener('drop', drop);
    return () => { el.removeEventListener('dragenter', enter); el.removeEventListener('dragover', over); el.removeEventListener('dragleave', leave); el.removeEventListener('drop', drop); ov.remove(); };
  };

  /* ---------- the dialog ---------- */
  api.open = o => {
    const dlg = document.createElement('dialog'); dlg.className = 'pgd'; dlg.setAttribute('aria-label', 'Your data');
    const ids = { ta: PG.id('pgd-ta'), file: PG.id('pgd-f'), lab: PG.id('pgd-l'), x: PG.id('pgd-x'), y: PG.id('pgd-y'), rem: PG.id('pgd-r') };
    dlg.innerHTML = `<div class="pgd-w">
<div class="pgd-h"><h2>Your data</h2><span class="pg-note">${esc(o.title || '')}</span><button type="button" class="btn pgd-x" aria-label="Close">Close</button></div>
<div class="pgd-b">
  <div class="pgd-col">
    <p class="pgd-st">1 · Bring a table</p>
    <div class="pgd-drop">
      <div class="btns"><button type="button" class="btn primary pgd-pick">Choose a file…</button><input type="file" id="${ids.file}" accept=".csv,.tsv,.txt,text/csv,text/plain" hidden></div>
      <p>…or drop a comma-separated values (CSV) file here, or paste a table below. The first row may name the columns; commas, tabs or semicolons separate them.</p>
      <label class="pg-note" for="${ids.ta}">Table text</label>
      <textarea class="pgd-ta" id="${ids.ta}" spellcheck="false" placeholder="sepal length,petal length,species&#10;5.1,1.4,setosa&#10;7.0,4.7,versicolor&#10;6.3,6.0,virginica"></textarea>
    </div>
    <p class="pgd-st">or start from real data</p>
    <div class="pgd-samples">${(o.samples || []).map(s => `<button type="button" class="pgd-sm" data-s="${esc(s.id)}" aria-pressed="false"><b>${esc(s.name)}</b><span>${esc(s.about)}</span></button>`).join('')}</div>
    <p class="pgd-src"></p>
  </div>
  <div class="pgd-col">
    <p class="pgd-st">2 · Choose the columns</p>
    <div class="pgd-roles">
      <div class="ctl pg-sel"><label for="${ids.lab}">Class label (the answer)</label><select id="${ids.lab}"></select></div>
      <div class="ctl pg-sel pgd-scale"></div>
      <div class="ctl pg-sel"><label for="${ids.x}">Horizontal axis x₁</label><select id="${ids.x}"></select></div>
      <div class="ctl pg-sel"><label for="${ids.y}">Vertical axis x₂</label><select id="${ids.y}"></select></div>
    </div>
    <div class="pgd-cls" role="group" aria-label="Classes to show"></div>
    <div class="pgd-out"></div>
    <div class="pgd-prev"><div class="pgd-cv"><canvas role="img" aria-label="Preview of the points"></canvas></div><ul class="pgd-msg"></ul></div>
    <div class="pgd-tw"></div>
  </div>
</div>
<div class="pgd-f"><span class="pgd-priv">Your table stays in this browser: it is read on your computer and never uploaded. Links you share keep only the settings, not the table.</span>
  <label class="chk pg-chk" for="${ids.rem}"><input type="checkbox" id="${ids.rem}"> <span>Remember it in this browser</span></label>
  <div class="btns"><button type="button" class="btn pgd-cancel">Cancel</button><button type="button" class="btn primary pgd-use" disabled>Use this data</button></div></div>
</div>`;
    (o.host || document.body).appendChild(dlg);
    const $ = s => dlg.querySelector(s);
    const kind = o.kind || 'class';
    if (kind !== 'class') {
      $('label[for="' + ids.lab + '"]').textContent = kind === 'target' ? 'Target: the number to predict (vertical axis)' : 'Groups (optional: they only color the points)';
      if (kind === 'target') { $('label[for="' + ids.x + '"]').textContent = 'Horizontal axis x'; $('#' + ids.y).closest('.ctl').hidden = true; $('.pgd-scale').hidden = true; }
    }
    // o.labels: a lab's own names for the columns it asks for, e.g. { target: 'Displacement', x: 'Time' }
    if (o.labels) { if (o.labels.target) $('label[for="' + ids.lab + '"]').textContent = o.labels.target; if (o.labels.x) $('label[for="' + ids.x + '"]').textContent = o.labels.x; }
    const ta = $('.pgd-ta'), selL = $('#' + ids.lab), selX = $('#' + ids.x), selY = $('#' + ids.y), useB = $('.pgd-use'), rem = $('#' + ids.rem);
    const segScale = PG.ui.seg($('.pgd-scale'), { label: 'Scale of the axes', value: 'auto', options: [['auto', 'Automatic', 'Each axis fills the plane; principal components share one scale'], ['each', 'Fill each', 'Stretch each axis to fill the plane'], ['same', 'Same', 'One scale for both axes: keeps the true shape']], onChange: () => rebuild() });
    $('.pgd-scale').replaceWith(segScale.el); segScale.el.classList.add('pgd-scale');
    let table = null, cols = null, built = null, name = '', sampleId = null, text = '', keep = null, parseT = 0;
    rem.checked = !!(o.current && o.current.remembered);

    function setText(t, nm, sid) {
      text = t; name = nm; sampleId = sid || null;
      ta.value = t.length > 200000 ? t.slice(0, 200000) + '\n…' : t;
      dlg.querySelectorAll('.pgd-sm').forEach(b => b.setAttribute('aria-pressed', b.dataset.s === sampleId));
      const s = (o.samples || []).find(x => x.id === sampleId);
      $('.pgd-src').innerHTML = s ? `<b>${esc(s.name)}</b>. ${s.cite}` : nm ? `<b>${esc(nm)}</b> · ${t.length < 1024 ? t.length + ' bytes' : (t.length / 1024).toFixed(1) + ' KB'}, read in your browser.` : '';
      rem.closest('label').hidden = !!s;
      reparse(s ? s.spec : null);
    }
    function reparse(spec) {
      const t = D.parse(text);
      $('.pgd-out').innerHTML = ''; table = null; cols = null;
      if (!text.trim()) { built = null; paintTable(); paintPreview(); useB.disabled = true; $('.pgd-msg').innerHTML = '<li>Choose a file, paste a table or pick a sample to begin.</li>'; return; }
      if (t.error) { built = null; $('.pgd-out').innerHTML = `<p class="pgd-err">${esc(t.error)}</p>`; paintTable(); paintPreview(); useB.disabled = true; $('.pgd-msg').innerHTML = ''; return; }
      table = t; cols = D.describe(t);
      const g = Object.assign(D.guess(cols), spec || {});
      const opt = (c, why) => `<option value="${c.i}">${esc(c.name)}${why ? ' · ' + why : ''}</option>`;
      const nums = cols.filter(c => c.numeric);
      selL.innerHTML = kind === 'target' ? nums.map(c => opt(c)).join('')
        : (kind === 'points' ? '<option value="-1">(none)</option>' : '') + cols.map(c => opt(c, c.numeric ? `numbers, ${c.unique > 1000 ? 'many' : c.unique} values` : `${c.unique} values`)).join('');
      selX.innerHTML = `<option value="pca">${kind === 'target' ? 'First principal component of the other number columns' : 'Principal components of all number columns'}</option>` + nums.map(c => opt(c)).join('');
      if (kind === 'target' && !(spec && spec.label != null)) { const last = nums[nums.length - 1]; g.label = last ? last.i : null; g.x = nums.length > 1 ? nums[0].i : null; if (g.x === g.label) g.x = null; }
      if (kind === 'points' && !(spec && spec.label != null) && g.label == null) g.label = -1;
      selY.innerHTML = nums.map(c => opt(c)).join('');
      if (g.label != null) selL.value = g.label;
      if (g.x != null) selX.value = g.x; else selX.value = 'pca';
      if (g.y != null) selY.value = g.y;
      keep = spec && spec.keep ? spec.keep.slice() : null;
      if (spec && spec.scale) segScale.set(spec.scale, true);
      rebuild();
    }
    function specNow() {
      const sc = segScale.get();
      return { kind, label: +selL.value, x: selX.value === 'pca' ? 'pca' : +selX.value, y: +selY.value, keep: keep || undefined, maxClasses: o.maxClasses || 3, maxRows: o.maxRows || 300, seed: 1, scale: sc === 'auto' ? undefined : sc };
    }
    function rebuild() {
      if (!table) return;
      selY.disabled = selX.value === 'pca';
      built = D.build(table, specNow());
      $('.pgd-out').innerHTML = built.error ? `<p class="pgd-err">${esc(built.error)}</p>` : '';
      useB.disabled = !!built.error;
      // the classes: tick up to three
      const lab = kind === 'target' ? null : cols[+selL.value], levels = lab ? lab.levels.filter(([v]) => !D.isMissing(v)) : [];
      const box = $('.pgd-cls');
      if (!built.error && levels.length > Math.min(2, o.maxClasses || 3) && levels.length <= 60) {
        const on = new Set(built.classes);
        box.innerHTML = `<span class="pg-note">Classes (up to ${o.maxClasses || 3}):</span>` + levels.map(([v, n]) => { const id = PG.id('pgd-c'); return `<label class="chk" for="${id}"><input type="checkbox" id="${id}" data-v="${esc(v)}"${on.has(v) ? ' checked' : ''}> ${esc(v)} <span class="pg-note">(${n})</span></label>`; }).join('');
        box.querySelectorAll('input').forEach(c => c.addEventListener('change', () => {
          const sel = [...box.querySelectorAll('input:checked')].map(i => i.dataset.v);
          if (sel.length > (o.maxClasses || 3)) { c.checked = false; return; }
          if (sel.length >= (kind === 'points' ? 1 : 2)) { keep = sel; rebuild(); }
        }));
      } else box.innerHTML = '';
      const msgs = (table.notes || []).concat(built.error ? [] : built.notes);
      if (!built.error) {
        msgs.unshift(built.target ? `${built.X.length} points: ${built.axes[0].name} across, ${built.axes[1].name} up.`
          : built.unlabeled ? `${built.X.length} points, no groups.` + (built.full && built.full.names.length > 2 ? ` The lab also gets all ${built.full.names.length} number columns.` : '')
          : `${built.X.length} points in ${built.classes.length} ${kind === 'points' ? 'groups' : 'classes'}: ${built.classes.map((c, k) => `${kind === 'points' ? k + 1 : 'ABCDEFGH'[k]} = ${c} (${built.counts[k]})`).join(', ')}.`);
        if (built.pca) msgs.push(`PC1 mixes mostly ${top(built.pca, 0)}; PC2 mostly ${top(built.pca, 1)}. Both use every number column, each scaled to mean 0 and variance 1.`);
        if (!built.target) msgs.push(built.scale === 'same' ? 'Both axes share one scale, so the shape of the cloud is true.' : 'Each axis is stretched to fill the plane (min → −0.9, max → 0.9). Distances then weigh both axes equally.');
      }
      $('.pgd-msg').innerHTML = msgs.map(m => `<li>${esc(m)}</li>`).join('');
      paintTable(); paintPreview();
    }
    const top = (p, k) => p.W[k].map((w, j) => [Math.abs(w), p.names[j]]).sort((a, b) => b[0] - a[0]).slice(0, 2).map(t => t[1]).join(' and ');
    function paintTable() {
      const tw = $('.pgd-tw');
      if (!table) { tw.innerHTML = ''; return; }
      const L = +selL.value, X = selX.value === 'pca' ? -1 : +selX.value, Y = selX.value === 'pca' || kind === 'target' ? -1 : +selY.value;
      const cl = i => (i === L ? 'r-lab' : i === X ? 'r-x' : i === Y ? 'r-y' : '');
      const role = i => (i === L ? (kind === 'target' ? 'target' : kind === 'points' ? 'groups' : 'label') : i === X ? 'x₁' : i === Y ? 'x₂' : cols[i].numeric ? 'number' : 'text');
      tw.innerHTML = `<table class="pgd-t"><thead><tr>${cols.map(c => `<th class="${cl(c.i)}" scope="col">${esc(c.name)}<i>${role(c.i)}${c.nMissing ? ' · ' + c.nMissing + ' missing' : ''}</i></th>`).join('')}</tr></thead><tbody>${table.rows.slice(0, 8).map(r => `<tr>${r.map((v, i) => `<td class="${cl(i)}">${esc(v)}</td>`).join('')}</tr>`).join('')}</tbody></table>` + (table.rows.length > 8 ? `<p class="pg-note" style="padding:.3em .6em">… ${table.rows.length - 8} more rows</p>` : '');
    }
    function paintPreview() {
      const cv = $('.pgd-cv canvas'), r = cv.getBoundingClientRect(); if (!r.width) return;
      const dpr = Math.min(2, devicePixelRatio || 1); cv.width = r.width * dpr; cv.height = r.height * dpr;
      const ctx = cv.getContext('2d'); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      const C = PG.col(), v = PG.view({ x0: -1, x1: 1, y0: -1, y1: 1 }, r.width, r.height, { equal: true, pad: 4 });
      ctx.fillStyle = C.surface; ctx.fillRect(0, 0, r.width, r.height);
      if (!built || built.error) { PG.text(ctx, 'no points yet', r.width / 2, r.height / 2, { C, align: 'center', color: C.ink2 }); return; }
      built.X.forEach((p, i) => { const k = built.y[i]; PG.marker(ctx, v.X(p[0]), v.Y(p[1]), 2.8, k % 3, (k < 3 ? C.cls : C.P)[k < 3 ? k : k % 8], PG.rgba(C.surface, 0.9), 0.8); });
      PG.text(ctx, built.axes[0].name, r.width / 2, r.height - 9, { C, align: 'center', size: 10.5, halo: true, color: C.ink2 });
      ctx.save(); ctx.translate(10, r.height / 2); ctx.rotate(-Math.PI / 2); PG.text(ctx, built.axes[1].name, 0, 0, { C, align: 'center', size: 10.5, halo: true, color: C.ink2 }); ctx.restore();
    }

    // wiring
    const fileIn = $('#' + ids.file);
    $('.pgd-pick').addEventListener('click', () => fileIn.click());
    const takeFile = f => api.readFile(f).then(t => setText(t, f.name), e => { $('.pgd-out').innerHTML = `<p class="pgd-err">${esc(e.message)}</p>`; });
    fileIn.addEventListener('change', () => { if (fileIn.files[0]) takeFile(fileIn.files[0]); fileIn.value = ''; });
    const drop = $('.pgd-drop');
    drop.addEventListener('dragover', e => { e.preventDefault(); drop.classList.add('on'); });
    drop.addEventListener('dragleave', () => drop.classList.remove('on'));
    drop.addEventListener('drop', e => { e.preventDefault(); drop.classList.remove('on'); const f = e.dataTransfer.files[0]; if (f) takeFile(f); else { const t = e.dataTransfer.getData('text'); if (t) setText(t, 'Dropped text'); } });
    ta.addEventListener('input', () => { clearTimeout(parseT); parseT = setTimeout(() => { text = ta.value; name = 'Pasted table'; sampleId = null; dlg.querySelectorAll('.pgd-sm').forEach(b => b.setAttribute('aria-pressed', 'false')); $('.pgd-src').innerHTML = ''; reparse(null); }, 250); });
    dlg.querySelectorAll('.pgd-sm').forEach(b => b.addEventListener('click', () => {
      const s = o.samples.find(x => x.id === b.dataset.s);
      $('.pgd-msg').innerHTML = '<li>Loading…</li>';
      api.sample(s).then(t => setText(t, s.name, s.id), () => { $('.pgd-out').innerHTML = `<p class="pgd-err">The sample could not be loaded. Check the connection and try again.</p>`; });
    }));
    selL.addEventListener('change', () => { keep = null; rebuild(); });
    selX.addEventListener('change', rebuild); selY.addEventListener('change', rebuild);
    const close = () => { dlg.close(); };
    dlg.addEventListener('close', () => { dlg.remove(); o.onClose && o.onClose(); });
    $('.pgd-x').addEventListener('click', close); $('.pgd-cancel').addEventListener('click', close);
    useB.addEventListener('click', () => {
      if (!built || built.error) return;
      const spec = specNow(); spec.keep = built.classes.slice();
      o.onUse(built, { name, text, spec, sample: sampleId, remembered: rem.checked });
      close();
    });

    dlg.showModal();
    if (o.current && o.current.text) setText(o.current.text, o.current.name, o.current.sample), reparse(o.current.spec);
    else if (o.file) takeFile(o.file);
    else reparse(null);
    return { el: dlg, close };
  };
})();
