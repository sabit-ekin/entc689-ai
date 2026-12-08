/* Editable, runnable Python: code cells and auto-graded exercises.
   - Editor: transparent <textarea> over a highlighted <pre>, line numbers,
     Tab/Shift+Tab, auto-indent after ':', Cmd/Ctrl+Enter to run.
   - Runner: Pyodide (CPython in WebAssembly) with NumPy, and matplotlib on demand.
     Tries the copy next to the page first, then the public CDN.
   - `course` (py/course.py) holds the shared datasets and plotting helpers; the same file
     is used by the browser, the local test harness and the student download.
   - matplotlib figures are captured as PNG images under the cell.

   Markup a lecture can use:
     <div class="cell" data-cell="l4-gd" data-plot="gd">
       <script type="text/x-python">...default code...</script></div>
     <div class="exercise" data-ex="l4-grad" data-title="Exercise 4.1">
       <div class="ex-q">...question...</div>
       <script type="text/x-python" class="starter">...</script>
       <script type="text/x-python" class="tests">check("name", condition, "hint")</script>
       <script type="text/x-python" class="solution">...</script></div> */
(function () {
  'use strict';
  const PY_SOURCES = ['pyodide/', 'https://cdn.jsdelivr.net/pyodide/v0.26.4/full/'];
  let pyPromise = null;

  function loadScript(src) {
    return new Promise((res, rej) => {
      const s = document.createElement('script');
      s.src = src; s.onload = res; s.onerror = () => rej(new Error('Could not load ' + src));
      document.head.appendChild(s);
    });
  }
  async function bootPython(status) {
    let lastErr;
    for (const base of PY_SOURCES) {
      try {
        const url = new URL(base, location.href).href;
        status('Loading Python (about 25 MB, first run only)…');
        if (!window.loadPyodide) await loadScript(url + 'pyodide.js');
        const py = await window.loadPyodide({ indexURL: url });
        status('Loading NumPy…');
        await py.loadPackage('numpy');
        const src = await fetch(new URL('py/course.py', location.href).href + '?v=' + (window.SITE_VERSION || '')).then(r => { if (!r.ok) throw new Error('course.py missing'); return r.text(); });
        py.FS.writeFile('/home/pyodide/course.py', src);
        py.runPython(`
import sys, os, warnings
os.environ["MPLBACKEND"] = "AGG"
warnings.filterwarnings("ignore", message=".*non-GUI backend.*")
if "/home/pyodide" not in sys.path:
    sys.path.insert(0, "/home/pyodide")

def _course_figs():
    if "matplotlib.pyplot" not in sys.modules:
        return []
    import io, base64, warnings
    import matplotlib.pyplot as plt
    out = []
    for n in plt.get_fignums():
        buf = io.BytesIO()
        plt.figure(n).savefig(buf, format="png", dpi=110, bbox_inches="tight")
        out.append(base64.b64encode(buf.getvalue()).decode())
    plt.close("all")
    return out
`);
        return py;
      } catch (e) { lastErr = e; window.loadPyodide = undefined; }
    }
    throw lastErr || new Error('Python could not start');
  }
  function python(status) {
    if (!pyPromise) pyPromise = bootPython(status).catch(e => { pyPromise = null; throw e; });
    return pyPromise;
  }

  // One Python interpreter serves every cell and exercise, with one stdout/stderr and one figure store, so jobs run
  // one at a time: package loading, binding the output, running and collecting figures happen inside one turn.
  let pyQueue = Promise.resolve(), pyBusy = false;
  function execute(code, write, status, extra) {
    if (pyBusy) status('Waiting for the code that is already running…');
    const job = pyQueue.then(() => { pyBusy = true; return executeNow(code, write, status, extra); }).finally(() => { pyBusy = false; });
    pyQueue = job.catch(() => {});   // a failed job does not block the next one
    return job;
  }
  // Run code in a fresh namespace; returns { ns, figs, error }.
  async function executeNow(code, write, status, extra) {
    const py = await python(status);
    status(/matplotlib/.test(code) ? 'Loading packages…' : 'Running…');
    py.setStdout({ batched: write }); py.setStderr({ batched: write });
    await py.loadPackagesFromImports(code + '\n' + (extra || ''));
    if (/matplotlib|plt\.|plot_/.test(code + (extra || ''))) await py.loadPackage(['matplotlib', 'six']);
    status('Running…');
    const ns = py.globals.get('dict')();
    let error = null;
    const t0 = performance.now();
    try {
      await py.runPythonAsync(code, { globals: ns });
      if (extra) await py.runPythonAsync(extra, { globals: ns });
    } catch (e) { error = e; }
    const ms = Math.round(performance.now() - t0);
    let figs = [];
    try { const f = py.globals.get('_course_figs')(); figs = f.toJs(); f.destroy(); } catch (e) { /* no figures */ }
    return { py, ns, figs, error, ms };
  }
  function formatError(e) {
    const msg = String(e && e.message || e).trim();
    const lines = msg.split('\n');
    const i = lines.findIndex(l => l.includes('File "<exec>"'));
    return (i >= 0 ? lines.slice(i).join('\n') : lines.slice(-4).join('\n')).replace(/File "<exec>"/g, 'Your code');
  }
  const UNAVAILABLE = 'Python could not start in this view.\n\nThe code runs when the course site is served from a normal web host (for example GitHub Pages) or from the local copy. This preview does not allow the Python runtime files. You can still edit, copy and reset the code here.';

  /* ---------------- editor ---------------- */
  function hl(code) {
    if (window.hljs) { try { return window.hljs.highlight(code, { language: 'python', ignoreIllegals: true }).value; } catch (e) { /* plain */ } }
    return code.replace(/[&<>]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c]));
  }
  const raw = s => (s ? s.textContent.replace(/^\n/, '').replace(/\s+$/, '') + '\n' : '');

  function buildEditor(host, def, storeKey, onRun) {
    host.innerHTML = '<div class="ed-in"><pre class="ed-gutter" aria-hidden="true">1</pre><div class="ed-code"><pre aria-hidden="true"><code class="language-python"></code></pre><textarea spellcheck="false" autocapitalize="off" autocomplete="off" autocorrect="off" wrap="off" aria-label="Python code editor"></textarea></div></div>';
    const ta = host.querySelector('textarea'), codeEl = host.querySelector('code'), gutter = host.querySelector('.ed-gutter');
    let saved = null;
    try { saved = localStorage.getItem(storeKey); } catch (e) { /* none */ }
    ta.value = saved != null ? saved : def;
    const listeners = [];
    function paint() {
      codeEl.innerHTML = hl(ta.value) + '\n';
      const n = ta.value.split('\n').length;
      gutter.textContent = Array.from({ length: n }, (_, i) => i + 1).join('\n');
      const edited = ta.value !== def;
      try { edited ? localStorage.setItem(storeKey, ta.value) : localStorage.removeItem(storeKey); } catch (e) { /* none */ }
      listeners.forEach(f => f(edited));
    }
    ta.addEventListener('input', paint);
    ta.addEventListener('keydown', e => {
      const s = ta.selectionStart, en = ta.selectionEnd, v = ta.value;
      if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') { e.preventDefault(); onRun(); return; }
      if (e.key === 'Escape') { ta.blur(); return; }
      if (e.key === 'Tab') {
        e.preventDefault();
        const ls = v.lastIndexOf('\n', s - 1) + 1;
        if (s === en && !e.shiftKey) { ta.setRangeText('    ', s, en, 'end'); paint(); return; }
        const le0 = v.indexOf('\n', en - (en > s && v[en - 1] === '\n' ? 1 : 0)), le = le0 < 0 ? v.length : le0;
        const nb = v.slice(ls, le).split('\n').map(l => e.shiftKey ? l.replace(/^ {1,4}/, '') : '    ' + l).join('\n');
        ta.setRangeText(nb, ls, le, 'select'); paint(); return;
      }
      if (e.key === 'Enter') {
        e.preventDefault();
        const line = v.slice(v.lastIndexOf('\n', s - 1) + 1, s);
        let ind = line.match(/^ */)[0];
        if (/:\s*(#.*)?$/.test(line)) ind += '    ';
        ta.setRangeText('\n' + ind, s, en, 'end'); paint();
      }
    });
    return {
      ta, paint,
      get value() { return ta.value; },
      set value(v) { ta.value = v; paint(); },
      onEdit(f) { listeners.push(f); }
    };
  }
  function copyBtn(btn, getText, focusEl) {
    btn.addEventListener('click', () => {
      const label = btn.textContent, done = m => { btn.textContent = m; setTimeout(() => (btn.textContent = label), 1400); };
      const fb = () => { focusEl.focus(); focusEl.select(); done('Selected'); };
      try { navigator.clipboard.writeText(getText()).then(() => done('Copied'), fb); } catch (e) { fb(); }
    });
  }
  function showFigs(box, figs) {
    box.innerHTML = '';
    (figs || []).forEach((b64, i) => { const img = new Image(); img.src = 'data:image/png;base64,' + b64; img.alt = 'Figure ' + (i + 1) + ' produced by the code'; box.appendChild(img); });
    box.hidden = !(figs && figs.length);
  }

  /* ---------------- code cell ---------------- */
  function mountCell(root, opts) {
    opts = opts || {};
    const def = raw(root.querySelector('script[type="text/x-python"]'));
    const id = root.dataset.cell || 'cell';
    root.innerHTML = `
      <div class="cell-bar"><span class="lang">Python</span><span class="edited" hidden>Edited</span><span class="sp"></span>
        <span class="kbd">⌘/Ctrl + Enter</span>
        <button class="btn primary" data-run>▶ Run</button><button class="btn" data-reset disabled>Reset to default</button><button class="btn" data-copy>Copy</button></div>
      <div class="cell-body"><div class="ed"></div>
        <div class="result">${opts.plotCanvas ? '<canvas class="runmap" aria-label="The path produced by your code"></canvas>' : ''}
          <div class="figs" hidden></div>
          <div class="run-status" aria-live="polite">Press Run to start Python. The first run downloads it once.</div>
          <pre class="console" hidden></pre></div></div>`;
    root.dataset.default = def;
    const out = root.querySelector('.console'), statusEl = root.querySelector('.run-status'), figs = root.querySelector('.figs');
    const runB = root.querySelector('[data-run]'), resetB = root.querySelector('[data-reset]'), badge = root.querySelector('.edited');
    const ed = buildEditor(root.querySelector('.ed'), def, 'py-cell:' + id, () => run());
    ed.onEdit(edited => { badge.hidden = !edited; resetB.disabled = !edited; });
    ed.paint();
    resetB.onclick = () => { ed.value = def; out.textContent = ''; out.hidden = true; showFigs(figs, []); statusEl.textContent = 'Reset to the default code.'; opts.onReset && opts.onReset(); };
    copyBtn(root.querySelector('[data-copy]'), () => ed.value, ed.ta);
    let busy = false;
    async function run() {
      if (busy) return;
      busy = true; runB.disabled = true;
      out.hidden = false; out.textContent = ''; out.classList.remove('err');
      const status = m => (statusEl.textContent = m), write = s => { out.textContent += s + '\n'; out.scrollTop = out.scrollHeight; };
      try {
        const r = await execute(ed.value, write, status);
        showFigs(figs, r.figs);
        if (r.error) { out.classList.add('err'); out.textContent += formatError(r.error); status('Your code raised an error.'); }
        else status(`Finished in ${r.ms} ms.` + (r.figs.length ? ` ${r.figs.length} figure${r.figs.length > 1 ? 's' : ''}.` : ''));
        if (opts.onResult) {
          const get = k => { const v = r.ns.get(k); if (v == null) return null; const j = v.toJs ? v.toJs() : v; if (v.destroy) v.destroy(); return j; };
          opts.onResult(r.error ? null : { ws: get('ws'), bs: get('bs') });
        }
        r.ns.destroy();
        if (!out.textContent) out.textContent = '(no printed output)';
      } catch (e) {
        out.classList.add('err'); out.textContent = UNAVAILABLE + '\n\n(' + String(e && e.message || e) + ')';
        status('Python is unavailable in this view.');
      } finally { busy = false; runB.disabled = false; }
    }
    runB.onclick = run;
    return { run, get code() { return ed.value; }, defaultCode: def };
  }

  /* ---------------- auto-graded exercise ---------------- */
  const HARNESS = `
_results = []
def check(name, cond, hint=""):
    try:
        ok = bool(cond)
    except Exception as e:
        ok, hint = False, f"{hint} ({type(e).__name__}: {e})"
    _results.append((name, ok, hint))
`;
  function mountExercise(root) {
    const id = root.dataset.ex || 'ex';
    const q = root.querySelector('.ex-q');
    const AI = k => (window.ActIcon ? window.ActIcon(k) : '');   // activity icons (js/icons-data.js)
    const starter = raw(root.querySelector('script.starter'));
    const tests = raw(root.querySelector('script.tests'));
    const solution = raw(root.querySelector('script.solution'));
    const title = root.dataset.title || 'Exercise';
    root.dataset.starter = starter; root.dataset.solution = solution;
    root.innerHTML = `
      <div class="ex-head"><b>${AI('auto')}${title}</b><span class="ex-state" aria-live="polite"></span></div>
      <div class="ex-q"></div>
      <div class="cell">
        <div class="cell-bar"><span class="lang">Python</span><span class="edited" hidden>Edited</span><span class="sp"></span>
          <button class="btn primary" data-check>✓ Check my code</button><button class="btn" data-reset disabled>Reset to starter</button><button class="btn" data-sol disabled title="Available after your first check">${AI('sol')}<span class="blbl">Show solution</span></button></div>
        <div class="cell-body one"><div class="ed"></div></div>
      </div>
      <ul class="tests" hidden></ul><pre class="console" hidden></pre>
      <div class="solution" hidden><div class="mini">${AI('sol')}Solution</div><pre><code class="language-python"></code></pre></div>`;
    root.querySelector('.ex-q').replaceWith(q || document.createElement('div'));
    const state = root.querySelector('.ex-state'), list = root.querySelector('.tests'), out = root.querySelector('.console');
    const checkB = root.querySelector('[data-check]'), resetB = root.querySelector('[data-reset]'), solB = root.querySelector('[data-sol]');
    const ed = buildEditor(root.querySelector('.ed'), starter, 'py-ex:' + id, () => check());
    ed.onEdit(edited => { root.querySelector('.edited').hidden = !edited; resetB.disabled = !edited; });
    ed.paint();
    const passed = () => window.Progress && Progress.has('ex', id);
    const setState = () => { state.textContent = passed() ? '✓ Passed' : ''; state.className = 'ex-state' + (passed() ? ' ok' : ''); };
    setState();
    let tries = 0;
    resetB.onclick = () => { ed.value = starter; list.hidden = true; out.hidden = true; };
    solB.onclick = () => {
      const s = root.querySelector('.solution'); s.hidden = !s.hidden;
      solB.querySelector('.blbl').textContent = s.hidden ? 'Show solution' : 'Hide solution';
      const c = s.querySelector('code'); c.innerHTML = hl(solution);
    };
    async function check() {
      checkB.disabled = true; list.hidden = true; out.hidden = true; out.textContent = '';
      const write = s => { out.hidden = false; out.textContent += s + '\n'; };
      const status = m => (state.textContent = m);
      try {
        const r = await execute(ed.value, write, status, HARNESS + tests);
        tries++; solB.disabled = false;
        if (r.error) {
          out.hidden = false; out.classList.add('err'); out.textContent += formatError(r.error);
          state.textContent = 'Your code raised an error'; state.className = 'ex-state bad';
        } else {
          const res = r.ns.get('_results').toJs();
          list.innerHTML = res.map(([n, ok, hint]) => `<li class="${ok ? 'ok' : 'bad'}"><b>${ok ? '✓' : '✗'}</b> ${n}${!ok && hint ? `<small>${AI('hint')}${hint}</small>` : ''}</li>`).join('');
          list.hidden = false;
          const all = res.length && res.every(x => x[1]);
          if (all && window.Progress) Progress.mark('ex', id);
          state.textContent = all ? '✓ All tests pass' : `${res.filter(x => x[1]).length} of ${res.length} tests pass`;
          state.className = 'ex-state ' + (all ? 'ok' : 'bad');
          out.classList.remove('err');
        }
        r.ns.destroy();
      } catch (e) {
        out.hidden = false; out.classList.add('err'); out.textContent = UNAVAILABLE;
        state.textContent = 'Python unavailable here'; state.className = 'ex-state bad';
      } finally { checkB.disabled = false; }
    }
    checkB.onclick = check;
    return { check };
  }

  /* ---------------- read-only listing (code that cannot run in the browser, e.g. PyTorch) ---------------- */
  function mountStatic(root) {
    const src = raw(root.querySelector('script[type="text/x-python"]'));
    const note = root.dataset.note || 'This code does not run in the browser. Copy it into Colab or your own Python.';
    root.classList.add('static');
    root.dataset.default = '';
    root.innerHTML = `<div class="cell-bar"><span class="lang">${root.dataset.lang || 'Python'}</span><span class="chip">read-only</span><span class="sp"></span><button class="btn" data-copy>Copy</button></div>
      <div class="static-note"></div><pre class="static-code"><code class="language-python"></code></pre>`;
    root.querySelector('.static-note').textContent = note;
    const codeEl = root.querySelector('code'); codeEl.innerHTML = hl(src);
    const btn = root.querySelector('[data-copy]');
    btn.addEventListener('click', () => {
      const label = btn.textContent, done = m => { btn.textContent = m; setTimeout(() => (btn.textContent = label), 1400); };
      const fb = () => { const r = document.createRange(); r.selectNodeContents(codeEl); const sel = getSelection(); sel.removeAllRanges(); sel.addRange(r); done('Selected'); };
      try { navigator.clipboard.writeText(src).then(() => done('Copied'), fb); } catch (e) { fb(); }
    });
  }

  window.PyCell = { mountCell, mountExercise, mountStatic, warm: s => python(s || (() => {})), highlight: hl };
})();
