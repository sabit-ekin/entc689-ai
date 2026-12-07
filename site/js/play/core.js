/* Playgrounds: the shared browser kit (window.PG). Loaded by app.js before a lab's own files.

   A lab file registers itself:   PG.register('slug', function mount(body, api) { ...; return { destroy() {} }; });
   body  = the empty working area of the lab (no frame: the page is the lab)
   api   = { params, save(obj), slug }   (params: the lab's settings from the link; save() writes them back)

   The kit gives every lab the same parts, so every lab looks and behaves the same:
     PG.layout(body)        → { rail, stage, insp, foot }   controls left, picture middle, Inspector right
     PG.canvas(parent, h)   → { el, fit() → { ctx, w, h } } a canvas that handles device pixel ratio
     PG.inspector(el, o)    → the "Why?" panel. The lab gives explain(sel) → card; the kit handles hover,
                              pin (click), Escape, and re-explains the pinned selection whenever the lab calls
                              refresh() after its state changed, so the math always matches the picture.
     PG.ui.*                → slider, select, seg (segmented buttons), check, buttons, metrics, group, note
     PG.runner(parent, o)   → Play / Step / Reset / speed, stops when hidden, respects reduced motion
     PG.col()               → colors read from the CSS tokens at draw time (light and dark both work)
     PG.view(box, w, h)     → maps data coordinates to pixels and back
     PG.field(ctx, ...)     → paints a function over the plane (decision regions, loss surfaces)
     PG.pointer(canvas, h)  → pointer events in canvas pixels (click, drag, hover)
     PG.fmt / PG.tex        → numbers for text and for MathJax
     PG.modes(body, list, value, onChange) → the maroon mode tab bar above the lab (Classic first; link parameter mx)
     PG.grow(body, o)       → no scrolling inside the lab: the rail shows everything, stage and Inspector stay in view
     PG.dg(ctx), PG.dpanel(parent, o) → SVG block diagrams with clickable boxes, and the panel that holds them
     PG.guessCard(o)        → the "guess first" card (buttons with data-guess)
*/
(function () {
  'use strict';
  const PG = (window.PG = window.PG || {});
  const labs = (PG._labs = PG._labs || {});
  let uid = 0;
  PG.id = p => (p || 'pg') + '-' + (++uid);
  PG.register = (slug, mount) => { labs[slug] = mount; };
  PG.has = slug => !!labs[slug];
  PG.mount = (slug, body, api) => labs[slug](body, api);

  const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  PG.css = css;
  PG.reduced = () => matchMedia('(prefers-reduced-motion: reduce)').matches;
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  PG.esc = esc;

  /* ---------- colors ---------- */
  function rgb(c) {
    c = (c || '').trim();
    if (c[0] === '#') { if (c.length === 4) c = '#' + [...c.slice(1)].map(x => x + x).join(''); const n = parseInt(c.slice(1, 7), 16); return [(n >> 16) & 255, (n >> 8) & 255, n & 255]; }
    const m = c.match(/[\d.]+/g); return m ? m.slice(0, 3).map(Number) : [128, 128, 128];
  }
  PG.rgb = rgb;
  PG.rgba = (c, a) => { const v = rgb(c); return `rgba(${v[0]},${v[1]},${v[2]},${a})`; };
  PG.mix = (c1, c2, t) => { const a = rgb(c1), b = rgb(c2); return `rgb(${a.map((v, i) => Math.round(v + (b[i] - v) * t)).join(',')})`; };
  PG.col = () => {
    const P = ['--p-blue', '--p-orange', '--p-teal', '--p-purple', '--p-gold', '--p-rose', '--p-green', '--p-slate'].map(css);
    return {
      cls: [P[0], P[1], P[2]], P, blue: P[0], orange: P[1], teal: P[2], purple: P[3], gold: P[4], rose: P[5], green: P[6], slate: P[7],
      ink: css('--ink'), ink2: css('--ink-2'), line: css('--line'), surface: css('--surface'), sunk: css('--sunk'), bg: css('--bg'),
      maroon: css('--maroon-ink'), good: css('--good'), warn: css('--warn'),
      font: css('--ui') || 'sans-serif', mono: css('--mono') || 'monospace',
      dark: rgb(css('--surface')).reduce((s, v) => s + v, 0) < 300
    };
  };
  // a smooth sequential scale through three palette colors (low → mid → high), t in [0, 1]
  PG.seq = (t, C) => { C = C || PG.col(); t = Math.max(0, Math.min(1, t)); return t < 0.5 ? PG.mix(C.surface, C.teal, t * 2) : PG.mix(C.teal, C.purple, (t - 0.5) * 2); };
  PG.onTheme = cb => {
    const mq = matchMedia('(prefers-color-scheme: dark)'), mo = new MutationObserver(cb);
    mq.addEventListener('change', cb); mo.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
    return () => { mq.removeEventListener('change', cb); mo.disconnect(); };
  };

  /* ---------- numbers ---------- */
  PG.fmt = (x, d) => { if (x === undefined || x === null || Number.isNaN(x)) return '–'; if (!isFinite(x)) return x > 0 ? '∞' : '−∞'; d = d == null ? 3 : d; const s = Math.abs(x) >= 1e5 || (Math.abs(x) < 1e-3 && x !== 0) ? x.toExponential(Math.max(1, d - 1)) : x.toFixed(d); return s.replace(/^-/, '−'); };
  PG.tex = {
    n: (x, d) => { if (!isFinite(x)) return x > 0 ? '\\infty' : '-\\infty'; d = d == null ? 3 : d; if (Math.abs(x) >= 1e5 || (Math.abs(x) < 1e-3 && x !== 0)) { const [m, e] = x.toExponential(Math.max(1, d - 1)).split('e'); return `${m}\\times 10^{${+e}}`; } return x.toFixed(d); },
    vec: (v, d) => '\\begin{bmatrix}' + v.map(x => PG.tex.n(x, d)).join('\\\\') + '\\end{bmatrix}',
    row: (v, d) => '\\begin{bmatrix}' + v.map(x => PG.tex.n(x, d)).join('&') + '\\end{bmatrix}',
    mat: (A, d) => '\\begin{bmatrix}' + A.map(r => r.map(x => PG.tex.n(x, d)).join('&')).join('\\\\') + '\\end{bmatrix}'
  };

  /* ---------- layout ---------- */
  PG.layout = (body, o) => {
    o = o || {};
    body.classList.add('pg-lab');
    body.innerHTML = `<div class="pg-dock" role="group" aria-label="Run"></div><div class="pg-rail" role="group" aria-label="Settings"></div><div class="pg-stage"></div><aside class="pg-insp" aria-label="Inspector"></aside>${o.foot ? '<div class="pg-foot"></div>' : ''}`;
    const L = { rail: body.querySelector('.pg-rail'), stage: body.querySelector('.pg-stage'), insp: body.querySelector('.pg-insp'), foot: body.querySelector('.pg-foot'), dock: body.querySelector('.pg-dock') };
    svgKeys(body); dock(L.rail, L.dock); keepFocus(body);
    return L;
  };
  // explain diagrams: every clickable box (an SVG <g data-id>) becomes a keyboard button with a name. Tab reaches one
  //   box per diagram, the arrow keys move between its boxes, Enter or Space does what a click does (Codex review)
  function svgKeys(root) {
    const boxes = svg => [...svg.querySelectorAll('g[data-id]')].filter(g => g.getClientRects().length);
    const up = () => {
      // each diagram sits in its own sideways scroller: on a phone it keeps readable text instead of shrinking (CSS)
      root.querySelectorAll('svg.pg-svg, svg.cl-svg').forEach(s => { const p = s.parentNode; if (p && !p.classList.contains('pg-svgx')) { const w = document.createElement('div'); w.className = 'pg-svgx'; p.insertBefore(w, s); w.appendChild(s); } });
      const fresh = root.querySelectorAll('svg g[data-id]:not([tabindex])');
      if (!fresh.length) return;
      const svgs = new Set();
      fresh.forEach(g => {
        g.setAttribute('tabindex', '-1');
        if (!g.hasAttribute('role')) g.setAttribute('role', 'button');
        if (!g.hasAttribute('aria-label')) g.setAttribute('aria-label', (g.textContent || '').replace(/\s+/g, ' ').trim() || g.getAttribute('data-id'));
        if (/(^|\s)on(\s|$)/.test(g.getAttribute('class') || '')) g.setAttribute('aria-pressed', 'true');
        const s = g.ownerSVGElement; if (s) svgs.add(s);
      });
      svgs.forEach(s => {
        if (s.getAttribute('role') === 'img') s.setAttribute('role', 'group');
        if (s.querySelector('g[data-id][tabindex="0"]')) return;
        const all = s.querySelectorAll('g[data-id]'), on = [...all].find(g => g.getAttribute('aria-pressed') === 'true');
        (on || all[0]).setAttribute('tabindex', '0');
      });
    };
    new MutationObserver(up).observe(root, { childList: true, subtree: true });
    root.addEventListener('keydown', e => {
      const t = e.target;
      if (!(t instanceof SVGElement) || !t.hasAttribute('data-id') || t.getAttribute('role') !== 'button') return;
      if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); t.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true })); return; }
      const d = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1, Home: -1e9, End: 1e9 }[e.key];
      if (!d || !t.ownerSVGElement) return;
      e.preventDefault();
      const all = boxes(t.ownerSVGElement), i = all.indexOf(t), n = all[Math.max(0, Math.min(all.length - 1, i + d))];
      if (n && n !== t) { t.setAttribute('tabindex', '-1'); n.setAttribute('tabindex', '0'); n.focus(); }
    });
  }
  // phones: the Run sections (and the switchers above them) move from the rail into a dock above the stage, so Play,
  //   Step and Generate come before the pictures (Codex review, Dec 2026). A comment marks each section's place in the
  //   rail: it goes back there on a wide screen, and leaves the dock when the lab rebuilds that part of the rail.
  const PHONE = '(max-width: 760px)';
  function dock(rail, box) {
    const mq = matchMedia(PHONE);
    let busy = false;
    const sync = () => {
      if (busy) return; busy = true;
      try {
        [...box.children].forEach(g => { if (!g._pgPh || !g._pgPh.isConnected) { g.remove(); return; } if (!mq.matches) g._pgPh.replaceWith(g); });
        if (mq.matches) {
          rail.querySelectorAll('.pg-slot, .pg-lead').forEach(g => { const ph = document.createComment('pg-dock'); g.before(ph); g._pgPh = ph; box.appendChild(g); });
          const kids = [...box.children].sort((a, b) => (a._pgPh.compareDocumentPosition(b._pgPh) & Node.DOCUMENT_POSITION_FOLLOWING ? -1 : 1));
          kids.forEach((g, i) => { if (box.children[i] !== g) box.insertBefore(g, box.children[i]); });
        }
      } finally { busy = false; }
    };
    new MutationObserver(sync).observe(rail, { childList: true, subtree: true });
    mq.addEventListener('change', sync);
  }
  // a lab that rebuilds a panel (a replay toolbar, a diagram) would drop the keyboard focus on the page: put it back
  //   on the control that matches the one that had it (same tag and data-* attributes, else the same place)
  function keepFocus(root) {
    let key = null;
    const HS = '.pg-dpanel, .pg-grp, .pg-insp, .pg-stage, .pg-dock, .pg-rail';
    const labOf = e => (e.labels && e.labels[0] ? e.labels[0].textContent : e.getAttribute('aria-label') || '').trim();
    const keyOf = e => {
      const at = e.hasAttribute('data-id') ? [e.getAttributeNode('data-id')] : [...e.attributes].filter(a => a.name.startsWith('data-') || a.name === 'id');
      // the hosts from the nearest out: a nested card rebuilt by its own control is gone, so the search widens
      const hosts = []; for (let h = e.closest(HS); h && root.contains(h); h = h.parentElement && h.parentElement.closest(HS)) hosts.push(h);
      hosts.push(root);
      const sel = e.tagName.toLowerCase() + at.map(a => `[${a.name}="${CSS.escape(a.value)}"]`).join('');
      return { el: e, sel, host: hosts[0], hosts, idx: [...hosts[0].querySelectorAll(e.tagName)].indexOf(e), tag: e.tagName, lab: labOf(e) };
    };
    root.addEventListener('focusin', e => { key = keyOf(e.target); });
    root.addEventListener('keydown', e => { if (e.target !== root && (!key || key.el !== e.target)) key = keyOf(e.target); }, true);   // also when the window had no focus event to give
    // leaving the control on purpose (it is still on the page) ends the watch; a control removed by a rebuild keeps it
    root.addEventListener('focusout', e => { const t = e.target; queueMicrotask(() => { if (key && key.el === t && t.isConnected) key = null; }); });
    new MutationObserver(() => {
      if (!key || key.el.isConnected || (document.activeElement && document.activeElement !== document.body)) return;
      const host = key.hosts.find(h => h.isConnected) || root;
      let t = host.querySelector(key.sel);
      // a rebuilt control has a new id: find it by its label, then (only in the same host) by its position
      if (!t && key.lab) t = [...host.querySelectorAll(key.tag)].find(x => labOf(x) === key.lab);
      if (!t && host === key.host && key.idx >= 0) t = host.querySelectorAll(key.tag)[key.idx];
      const k = key; key = null;
      if (t && t.getClientRects().length && !t.disabled) t.focus({ preventScroll: true });
      else if (k.host.isConnected && k.host.tabIndex >= 0) k.host.focus({ preventScroll: true });
    }).observe(root, { childList: true, subtree: true });
  }
  PG.canvas = (parent, o) => {
    o = o || {};
    const wrap = document.createElement('div'); wrap.className = 'pg-cv' + (o.cls ? ' ' + o.cls : '');
    const el = document.createElement('canvas'); el.tabIndex = o.focus === false ? -1 : 0;
    el.setAttribute('role', 'img'); el.setAttribute('aria-label', o.label || 'Playground picture');
    if (o.square) wrap.classList.add('sq');
    if (o.height) wrap.style.height = o.height;
    // a drag canvas lets a vertical swipe scroll the page; PG.pointer blocks the scroll only when a press starts a drag
    if (o.drag) el.style.touchAction = 'pan-y pinch-zoom';
    // o.passive: a picture with nothing to press or select is left out of the keyboard's tab order
    if (o.passive) el.tabIndex = -1;
    wrap.appendChild(el); parent.appendChild(wrap);
    if (o.caption) { const c = document.createElement('div'); c.className = 'pg-cap'; c.innerHTML = o.caption; wrap.appendChild(c); }
    return {
      el, wrap,
      fit() {
        const r = el.getBoundingClientRect(), dpr = Math.min(2.5, window.devicePixelRatio || 1);
        const w = Math.max(10, r.width), h = Math.max(10, r.height);
        if (el.width !== Math.round(w * dpr) || el.height !== Math.round(h * dpr)) { el.width = Math.round(w * dpr); el.height = Math.round(h * dpr); }
        const ctx = el.getContext('2d'); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.lineJoin = 'round'; ctx.lineCap = 'round';
        return { ctx, w, h, dpr };
      },
      visible: () => !!el.offsetParent
    };
  };
  // data box {x0, x1, y0, y1} → pixel box (keeps aspect when o.equal)
  PG.view = (b, w, h, o) => {
    o = o || {}; const pad = o.pad == null ? 0 : o.pad;
    let sx = (w - 2 * pad) / (b.x1 - b.x0), sy = (h - 2 * pad) / (b.y1 - b.y0), ox = pad, oy = pad;
    if (o.equal) { const s = Math.min(sx, sy); ox += ((w - 2 * pad) - s * (b.x1 - b.x0)) / 2; oy += ((h - 2 * pad) - s * (b.y1 - b.y0)) / 2; sx = sy = s; }
    return { X: x => ox + (x - b.x0) * sx, Y: y => oy + (b.y1 - y) * sy, ix: px => b.x0 + (px - ox) / sx, iy: py => b.y1 - (py - oy) / sy, sx, sy, b, w, h };
  };
  // paint f(x, y) → [r, g, b] (or a CSS color) over the view at a coarse resolution, smoothed by the browser
  PG.field = (ctx, v, f, o) => {
    o = o || {}; const res = o.res || 3, W = Math.ceil(v.w / res), H = Math.ceil(v.h / res);
    const off = PG._off || (PG._off = document.createElement('canvas')); off.width = W; off.height = H;
    const oc = off.getContext('2d'), img = oc.createImageData(W, H), d = img.data;
    for (let j = 0; j < H; j++) { const y = v.iy((j + 0.5) * res); for (let i = 0; i < W; i++) { const c = f(v.ix((i + 0.5) * res), y), k = 4 * (j * W + i); d[k] = c[0]; d[k + 1] = c[1]; d[k + 2] = c[2]; d[k + 3] = c[3] == null ? 255 : c[3]; } }
    oc.putImageData(img, 0, 0);
    ctx.save(); ctx.imageSmoothingEnabled = true; ctx.drawImage(off, 0, 0, W, H, 0, 0, W * res, H * res); ctx.restore();
  };
  // marching squares: the level-c contour of a grid of values g[j][i] sampled on the view at step px
  PG.contour = (ctx, v, f, c, o) => {
    o = o || {}; const step = o.step || 6, W = Math.ceil(v.w / step) + 1, H = Math.ceil(v.h / step) + 1, g = [];
    for (let j = 0; j < H; j++) { const r = []; for (let i = 0; i < W; i++) r.push(f(v.ix(i * step), v.iy(j * step)) - c); g.push(r); }
    ctx.beginPath();
    const lerp = (a, b) => a / (a - b);
    for (let j = 0; j < H - 1; j++) for (let i = 0; i < W - 1; i++) {
      const a = g[j][i], b = g[j][i + 1], cc = g[j + 1][i + 1], d = g[j + 1][i], pts = [];
      if ((a > 0) !== (b > 0)) pts.push([(i + lerp(a, b)) * step, j * step]);
      if ((b > 0) !== (cc > 0)) pts.push([(i + 1) * step, (j + lerp(b, cc)) * step]);
      if ((d > 0) !== (cc > 0)) pts.push([(i + lerp(d, cc)) * step, (j + 1) * step]);
      if ((a > 0) !== (d > 0)) pts.push([i * step, (j + lerp(a, d)) * step]);
      if (pts.length >= 2) { ctx.moveTo(pts[0][0], pts[0][1]); ctx.lineTo(pts[1][0], pts[1][1]); }
      if (pts.length === 4) { ctx.moveTo(pts[2][0], pts[2][1]); ctx.lineTo(pts[3][0], pts[3][1]); }
    }
    ctx.stroke();
  };
  // a class marker: circle (0), square (1), triangle (2): shape as well as color tells the classes apart
  PG.marker = (ctx, x, y, r, cls, fill, stroke, lw) => {
    ctx.beginPath();
    if (cls === 1) ctx.rect(x - r * 0.88, y - r * 0.88, r * 1.76, r * 1.76);
    else if (cls === 2) { ctx.moveTo(x, y - r * 1.15); ctx.lineTo(x + r * 1.05, y + r * 0.75); ctx.lineTo(x - r * 1.05, y + r * 0.75); ctx.closePath(); }
    else ctx.arc(x, y, r, 0, 2 * Math.PI);
    if (fill) { ctx.fillStyle = fill; ctx.fill(); }
    if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = lw || 1.4; ctx.stroke(); }
  };
  PG.text = (ctx, s, x, y, o) => {
    o = o || {}; const C = o.C || PG.col();
    ctx.font = `${o.bold ? 700 : 600} ${o.size || 12}px ${o.mono ? C.mono : C.font}`; ctx.textAlign = o.align || 'left'; ctx.textBaseline = o.base || 'middle';
    if (o.halo) { ctx.lineWidth = 3.5; ctx.strokeStyle = PG.rgba(C.surface, 0.9); ctx.strokeText(s, x, y); }
    ctx.fillStyle = o.color || C.ink; ctx.fillText(s, x, y);
  };
  // PG.abBadge(ctx, 'A', x, y, color, label): the round A/B badge the rail's method sections also carry, then a label
  PG.abBadge = (ctx, letter, x, y, color, label, o) => {
    o = o || {}; const C = o.C || PG.col(), r = o.r || 10;
    ctx.beginPath(); ctx.arc(x + r, y, r, 0, 7); ctx.fillStyle = color; ctx.fill();
    ctx.lineWidth = 2; ctx.strokeStyle = PG.rgba(C.surface, 0.9); ctx.stroke();
    PG.text(ctx, letter, x + r, y + 0.5, { C, bold: true, size: r * 1.25, align: 'center', color: C.surface });   // white in light, near-black in dark: readable on the bright dark-theme fills
    if (label) PG.text(ctx, label, x + 2 * r + 6, y, { C, bold: true, size: o.size || 12.5, halo: true, color: o.color });
  };
  PG.arrow = (ctx, x0, y0, x1, y1, o) => {
    o = o || {}; const a = Math.atan2(y1 - y0, x1 - x0), h = o.head || 7;
    ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.strokeStyle = o.color; ctx.lineWidth = o.lw || 2; ctx.stroke();
    ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x1 - h * Math.cos(a - 0.45), y1 - h * Math.sin(a - 0.45)); ctx.lineTo(x1 - h * Math.cos(a + 0.45), y1 - h * Math.sin(a + 0.45)); ctx.closePath(); ctx.fillStyle = o.color; ctx.fill();
  };
  // covariance ellipse (k standard deviations) of a 2-D Gaussian in data space
  PG.ellipse = (ctx, v, m, S, k) => {
    const a = S[0][0], b = S[0][1], d = S[1][1], tr = a + d, dt = a * d - b * b, disc = Math.sqrt(Math.max(0, tr * tr / 4 - dt));
    const l1 = tr / 2 + disc, l2 = Math.max(1e-12, tr / 2 - disc), th = Math.abs(b) < 1e-15 ? (a >= d ? 0 : Math.PI / 2) : Math.atan2(l1 - a, b);
    ctx.beginPath();
    for (let i = 0; i <= 64; i++) { const t = 2 * Math.PI * i / 64, u = k * Math.sqrt(l1) * Math.cos(t), w = k * Math.sqrt(l2) * Math.sin(t); const x = m[0] + u * Math.cos(th) - w * Math.sin(th), y = m[1] + u * Math.sin(th) + w * Math.cos(th); i ? ctx.lineTo(v.X(x), v.Y(y)) : ctx.moveTo(v.X(x), v.Y(y)); }
    ctx.closePath();
  };

  /* ---------- pointer: positions in CSS pixels of the canvas ---------- */
  PG.pointer = (el, h) => {
    let down = null, moved = false;
    const pos = e => { const r = el.getBoundingClientRect(); return { x: e.clientX - r.left, y: e.clientY - r.top, e }; };
    const onDown = e => { if (e.button > 0 && e.pointerType === 'mouse' && !h.context) return; down = pos(e); moved = false; if (h.down && h.down(down) === true) { el.setPointerCapture(e.pointerId); e.preventDefault(); } else down.free = true; };
    const onMove = e => { const p = pos(e); if (down) { if (Math.hypot(p.x - down.x, p.y - down.y) > 4) moved = true; if (!down.free && h.drag) h.drag(p, down); } else if (h.hover && e.pointerType !== 'touch') h.hover(p); };
    const onUp = e => { const p = pos(e); if (down) { if (!moved && h.click) h.click(p); if (!down.free && h.up) h.up(p); } down = null; };
    const onLeave = () => { if (!down && h.leave) h.leave(); };
    const onCtx = e => { if (h.context) { e.preventDefault(); h.context(pos(e)); } };
    // touch: the page scrolls on a swipe unless the press started a drag (h.down returned true)
    const onTouch = e => { if (down && !down.free && e.cancelable) e.preventDefault(); };
    el.addEventListener('pointerdown', onDown); el.addEventListener('pointermove', onMove); el.addEventListener('pointerup', onUp); el.addEventListener('pointercancel', () => (down = null)); el.addEventListener('pointerleave', onLeave); el.addEventListener('contextmenu', onCtx);
    el.addEventListener('touchstart', onTouch, { passive: false }); el.addEventListener('touchmove', onTouch, { passive: false });
    return () => { el.removeEventListener('pointerdown', onDown); el.removeEventListener('pointermove', onMove); el.removeEventListener('pointerup', onUp); el.removeEventListener('pointerleave', onLeave); el.removeEventListener('contextmenu', onCtx); el.removeEventListener('touchstart', onTouch); el.removeEventListener('touchmove', onTouch); };
  };

  /* ---------- controls (host classes .ctl .btns .metrics inside the blue frame) ---------- */
  const ui = (PG.ui = {});
  const mk = (parent, tag, cls, html) => { const e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; parent.appendChild(e); return e; };
  PG.el = mk;
  // o.run: a Run section (Play, Step, Generate…), placed at the top of its panel, below any o.lead switcher, after
  //   earlier Run sections (instructor, Dec 2026: "play/generate should be on top in all").
  // o.lead: a switcher that stays above the Run section (Topic, Part).
  // o.ab: 'A' or 'B', with o.color a palette name ('blue', 'purple', …) matching how the stage draws that method:
  //   a colored edge and a lettered badge, so the two methods are easy to tell apart. Rename with ui.retitle.
  ui.group = (parent, title, o) => {
    o = o || {};
    // pg-slot, not pg-run: that class is the runner's own Play/Step/Reset row
    const cls = ['pg-grp', o.cls, o.run && 'pg-slot', o.lead && 'pg-lead', o.ab && 'pg-ab'].filter(Boolean).join(' ');
    const g = mk(parent, 'section', cls);
    if (o.ab) { g.dataset.ab = o.ab; g.style.setProperty('--abc', `var(--p-${o.color || (o.ab === 'B' ? 'purple' : 'blue')})`); }
    if (title || o.ab) { mk(g, 'h3', 'pg-gh'); ui.retitle(g, title); }
    if (o.run) {
      const before = [...parent.children].find(c => c !== g && c.classList.contains('pg-grp') && !c.classList.contains('pg-lead') && !c.classList.contains('pg-slot'));   // the first ordinary group
      if (before) parent.insertBefore(g, before);
    }
    return g;
  };
  // ui.abHead(g, ab, title, color): (re)write the heading of a group whose controls are rebuilt, with the A/B badge and
  //   edge when ab is 'A' or 'B' and without them when ab is null (one method shown)
  ui.abHead = (g, ab, title, color) => {
    g.classList.toggle('pg-ab', !!ab);
    if (ab) { g.dataset.ab = ab; g.style.setProperty('--abc', `var(--p-${color || (ab === 'B' ? 'purple' : 'blue')})`); }
    else { delete g.dataset.ab; g.style.removeProperty('--abc'); }
    if (!g.querySelector(':scope > .pg-gh')) g.insertBefore(document.createElement('h3'), g.firstChild).className = 'pg-gh';
    ui.retitle(g, title);
  };
  ui.retitle = (g, title) => {
    const h = g.querySelector(':scope > .pg-gh'); if (!h) return;
    h.innerHTML = (g.dataset.ab ? `<span class="pg-abb" aria-hidden="true">${esc(g.dataset.ab)}</span>` : '') + esc(title || '');
  };
  ui.note = (parent, html, cls) => mk(parent, 'p', 'pg-note' + (cls ? ' ' + cls : ''), html);
  ui.slider = (parent, o) => {
    const id = PG.id('pgs'), box = mk(parent, 'div', 'ctl');
    box.innerHTML = `<div class="r"><label for="${id}">${o.label}</label><output for="${id}"></output></div><input type="range" id="${id}" min="${o.min}" max="${o.max}" step="${o.step || 1}">`;
    const inp = box.querySelector('input'), out = box.querySelector('output'), fmt = o.fmt || (v => String(v));
    const val = () => (o.map ? o.map(+inp.value) : +inp.value);
    const show = () => (out.textContent = fmt(val()));
    inp.value = o.unmap ? o.unmap(o.value) : o.value; show();
    inp.addEventListener('input', () => { show(); o.onInput && o.onInput(val()); });
    inp.addEventListener('change', () => { o.onChange && o.onChange(val()); });
    return { el: box, input: inp, get: val, set(v, quiet) { inp.value = o.unmap ? o.unmap(v) : v; show(); if (!quiet) o.onInput && o.onInput(val()); }, show };
  };
  ui.select = (parent, o) => {
    const id = PG.id('pgsel'), box = mk(parent, 'div', 'ctl pg-sel');
    box.innerHTML = `<label for="${id}">${o.label}</label><select id="${id}">${o.options.map(([v, t]) => `<option value="${esc(v)}">${esc(t)}</option>`).join('')}</select>`;
    const s = box.querySelector('select'); s.value = o.value;
    s.addEventListener('change', () => o.onChange && o.onChange(s.value));
    return { el: box, input: s, get: () => s.value, set(v, quiet) { s.value = v; if (!quiet) o.onChange && o.onChange(v); } };
  };
  // segmented buttons: one of a few choices, always visible
  ui.seg = (parent, o) => {
    const box = mk(parent, 'div', 'ctl pg-segw'), lid = PG.id('pgseg');
    box.innerHTML = (o.label ? `<div class="r"><span id="${lid}">${o.label}</span></div>` : '') + `<div class="pg-seg" role="radiogroup"${o.label ? ` aria-labelledby="${lid}"` : ''}>${o.options.map(([v, t, tip]) => `<button type="button" role="radio" data-v="${esc(v)}"${tip ? ` title="${esc(tip)}"` : ''}>${t}</button>`).join('')}</div>`;
    const bs = [...box.querySelectorAll('button')];
    let cur = o.value;
    const paint = () => bs.forEach(b => { const on = b.dataset.v === String(cur); b.setAttribute('aria-checked', on); b.tabIndex = on ? 0 : -1; });
    bs.forEach((b, i) => {
      b.addEventListener('click', () => { cur = b.dataset.v; paint(); o.onChange && o.onChange(cur); });
      b.addEventListener('keydown', e => { const d = e.key === 'ArrowRight' || e.key === 'ArrowDown' ? 1 : e.key === 'ArrowLeft' || e.key === 'ArrowUp' ? -1 : 0; if (d) { e.preventDefault(); const nb = bs[(i + d + bs.length) % bs.length]; nb.focus(); nb.click(); } });
    });
    paint();
    return { el: box, get: () => cur, set(v, quiet) { cur = String(v); paint(); if (!quiet) o.onChange && o.onChange(cur); } };
  };
  ui.check = (parent, o) => {
    const id = PG.id('pgc'), box = mk(parent, 'label', 'chk pg-chk');
    box.setAttribute('for', id); box.innerHTML = `<input type="checkbox" id="${id}"> <span>${o.label}</span>`;
    const c = box.querySelector('input'); c.checked = !!o.value;
    c.addEventListener('change', () => o.onChange && o.onChange(c.checked));
    return { el: box, input: c, get: () => c.checked, set(v, quiet) { c.checked = !!v; if (!quiet) o.onChange && o.onChange(c.checked); } };
  };
  ui.buttons = (parent, list) => {
    const box = mk(parent, 'div', 'btns');
    const out = list.map(b => { const e = mk(box, 'button', 'btn' + (b.primary ? ' primary' : '')); e.type = 'button'; e.innerHTML = b.label; if (b.title) e.title = b.title; e.addEventListener('click', () => b.onClick(e)); return e; });
    return { el: box, btns: out };
  };
  ui.metrics = (parent, labels) => {
    const box = mk(parent, 'div', 'metrics pg-met');
    const cells = labels.map(l => { const d = mk(box, 'div', 'pg-mt'); d.innerHTML = `<span>${l}</span><b>–</b>`; return d.querySelector('b'); });
    return { el: box, set: (...vals) => vals.forEach((v, i) => { if (cells[i]) cells[i].textContent = v; }) };
  };
  // a legend row of colored swatches: [[color, label, shape]]
  ui.legend = (parent, items) => {
    const box = mk(parent, 'div', 'pg-leg');
    const paint = its => (box.innerHTML = its.map(([c, l, s]) => `<span><i class="sh${s == null ? '' : s}" style="--c:${c}"></i>${l}</span>`).join(''));
    paint(items); return { el: box, set: paint };
  };

  /* ---------- runner: Play / Pause, Step, Reset, speed ---------- */
  PG.runner = (parent, o) => {
    const box = mk(parent, 'div', 'pg-run');
    // in a Run section (PG.ui.group o.run) Play/Step/Reset come first, right under the heading
    if (parent.classList.contains('pg-slot')) {
      const head = parent.querySelector(':scope > .pg-gh');
      parent.insertBefore(box, head ? head.nextSibling : parent.firstChild);
    }
    const bPlay = mk(box, 'button', 'btn primary'); bPlay.type = 'button';
    const bStep = mk(box, 'button', 'btn'); bStep.type = 'button'; bStep.textContent = o.stepLabel || 'Step';
    const bReset = mk(box, 'button', 'btn'); bReset.type = 'button'; bReset.textContent = 'Reset';
    const info = mk(box, 'span', 'pg-runinfo');
    let sp = null;
    if (o.speeds) sp = ui.seg(box, { label: '', options: o.speeds.map((s, i) => [String(i), s[0], 'Speed']), value: String(o.speed || 0), onChange: () => {} });
    let playing = false, raf = 0, last = 0, acc = 0;
    const per = () => (o.speeds ? o.speeds[+sp.get()][1] : (o.perFrame || 1));
    const paint = () => { bPlay.innerHTML = playing ? '<span aria-hidden="true">❚❚</span> Pause' : '<span aria-hidden="true">▶</span> ' + (o.playLabel || 'Play'); bPlay.setAttribute('aria-pressed', playing); };
    const stop = () => { playing = false; cancelAnimationFrame(raf); raf = 0; paint(); };
    const frame = ts => {
      raf = 0;
      if (!playing) return;
      if (o.visible && !o.visible()) { stop(); return; }
      const n = per(); let more = true;
      if (n < 1) { acc += n; if (acc >= 1) { acc -= 1; more = o.step(); } } else for (let i = 0; i < n && more; i++) more = o.step();
      o.draw && o.draw();
      if (more === false) { stop(); o.done && o.done(); return; }
      raf = requestAnimationFrame(frame);
    };
    const play = () => {
      if (PG.reduced() && o.toEnd) { o.toEnd(); o.draw && o.draw(); return; }   // reduced motion: jump to the end
      playing = true; paint(); last = 0; raf = requestAnimationFrame(frame);
    };
    bPlay.addEventListener('click', () => (playing ? stop() : play()));
    bStep.addEventListener('click', () => { stop(); o.step(); o.draw && o.draw(); });
    bReset.addEventListener('click', () => { stop(); o.reset(); o.draw && o.draw(); });
    paint();
    return { el: box, stop, play, playing: () => playing, info: t => (info.textContent = t), destroy: stop };
  };

  /* ---------- Inspector ---------- */
  /* A card: { kicker, title, body (HTML, may hold \( \) math), tex (display formula or list), rows ([[name, value]]),
     steps ([html]), foot (HTML), mini(ctx, w, h) for a small drawing, color (a CSS color for the accent) }
     The lab gives explain(sel) → card; sel is anything the lab uses to name a selected thing ({kind, id, ...}).
     same(a, b) says whether two selections are the same thing (default: same kind and id). */
  PG.inspector = (el, o) => {
    el.classList.add('pg-insp');
    el.innerHTML = '<div class="pg-ih"><span class="pg-ik">Inspector</span><span class="pg-ipin" hidden>Pinned · <button type="button" class="pg-iclr">clear</button></span></div><div class="pg-ib" aria-live="polite"></div>';
    const body = el.querySelector('.pg-ib'), pinTag = el.querySelector('.pg-ipin');
    let pinned = null, hovered = null, shown = '', tsq = Promise.resolve(), hoverT = 0;
    const same = o.same || ((a, b) => a && b && a.kind === b.kind && a.id === b.id);
    const render = sel => {
      const c = sel ? o.explain(sel) : (o.idle ? o.idle() : null);
      if (!c) return;
      const tex = c.tex ? (Array.isArray(c.tex) ? c.tex : [c.tex]) : [];
      const html = (c.kicker ? `<div class="pg-ikick"${c.color ? ` style="--ac:${c.color}"` : ''}>${c.kicker}</div>` : '')
        + (c.title ? `<h4>${c.title}</h4>` : '')
        + (c.body ? `<div class="pg-itx">${c.body}</div>` : '')
        + tex.map(t => `<div class="pg-ieq">$$${t}$$</div>`).join('')
        + (c.steps ? `<ol class="pg-isteps">${c.steps.map(s => `<li>${s}</li>`).join('')}</ol>` : '')
        + (c.rows ? `<table class="pg-irows">${c.rows.map(r => `<tr><th>${r[0]}</th><td>${r[1]}</td></tr>`).join('')}</table>` : '')
        + (c.mini ? '<canvas class="pg-imini" aria-hidden="true"></canvas>' : '')
        + (c.foot ? `<div class="pg-ifoot">${c.foot}</div>` : '');
      if (html === shown && !c.mini) return;
      shown = html; body.innerHTML = html;
      if (c.mini) { const cv = body.querySelector('.pg-imini'), r = cv.getBoundingClientRect(), dpr = Math.min(2, devicePixelRatio || 1); cv.width = r.width * dpr; cv.height = r.height * dpr; const cx = cv.getContext('2d'); cx.setTransform(dpr, 0, 0, dpr, 0, 0); c.mini(cx, r.width, r.height); }
      const mj = window.MathJax;
      if (mj && mj.startup && mj.startup.promise && /\\\(|\$\$/.test(html)) {
        const node = body;
        tsq = tsq.then(() => mj.startup.promise).then(() => { if (node.isConnected && shown === html) { mj.typesetClear && mj.typesetClear([node]); return mj.typesetPromise([node]); } }).catch(() => {});
      }
    };
    const api = {
      pin(sel) { pinned = sel; pinTag.hidden = !sel; render(sel || hovered); o.onPin && o.onPin(sel); },
      toggle(sel) { if (sel && pinned && same(sel, pinned)) api.pin(null); else api.pin(sel); },
      hover(sel) {
        if (sel && hovered && same(sel, hovered)) return;
        hovered = sel; clearTimeout(hoverT);
        if (pinned) return;
        hoverT = setTimeout(() => render(hovered), sel ? 60 : 250);
      },
      refresh() { render(pinned || hovered); },
      get pinned() { return pinned; },
      get hovered() { return hovered; },
      active: () => pinned || hovered,
      destroy() { clearTimeout(hoverT); }
    };
    el.querySelector('.pg-iclr').addEventListener('click', () => api.pin(null));
    el.addEventListener('keydown', e => { if (e.key === 'Escape' && pinned) { e.stopPropagation(); api.pin(null); } });
    render(null);
    return api;
  };

  /* ---------- explain modes: a maroon tab bar above the lab ---------- */
  // PG.modes(body, list, value, onChange) → { get(), set(v) (no callback), destroy() }
  //   list = [[key, label, tooltip], ...]; the first is "Classic" (the lab as it was). The lab keeps the mode in its own
  //   state and writes it to the link as mx (left out for classic), so old links open unchanged.
  PG.modes = (body, list, value, onChange) => {
    let cur = list.some(x => x[0] === value) ? value : list[0][0];
    const bar = document.createElement('nav');
    bar.className = 'pg-top'; bar.setAttribute('aria-label', 'Modes');
    bar.innerHTML = list.map(x => `<button type="button" data-mix="${esc(x[0])}" aria-pressed="${x[0] === cur}" title="${esc(x[2] || '')}">${esc(x[1])}</button>`).join('');
    body.parentNode.insertBefore(bar, body);
    const show = () => bar.querySelectorAll('[data-mix]').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.mix === cur)));
    bar.addEventListener('click', e => { const b = e.target.closest('[data-mix]'); if (b && b.dataset.mix !== cur) { cur = b.dataset.mix; show(); onChange(cur); } });
    return { el: bar, get: () => cur, set(v) { if (list.some(x => x[0] === v)) { cur = v; show(); } }, destroy() { bar.remove(); } };
  };

  /* ---------- no scrolling inside a lab ---------- */
  // PG.grow(body, o): the rail shows all its controls (the page scrolls, not the rail) and the Inspector stays in view.
  //   o.stick (default true): the stage keeps a fixed height that fits the window and stays in view while the rail
  //     scrolls past, so canvases sized with fr rows keep their shape. Use o.stick = false when the stage holds
  //     panels that must grow with their content (then give every canvas in it a fixed height or an aspect ratio).
  PG.grow = (body, o) => {
    o = o || {};
    body.classList.add('pg-grow');
    if (o.stick !== false) body.classList.add('pg-stick');
    return { stick(on) { body.classList.toggle('pg-stick', !!on); } };
  };

  /* ---------- block diagrams (SVG, 640 units wide, scale to the panel) ---------- */
  // const D = PG.dg({ sel, dim, prefix }) → { node(id, x, y, w, h, color, t1, t2, extra), edge(x1, y1, x2, y2, lit, width, color),
  //   lab(x, y, text, cls ('h' header, 's' small), anchor, color), svg(height, body) }
  //   color: a palette name (blue, orange, teal, purple, gold, rose, green, slate). Boxes carry data-id = prefix + id;
  //   sel (the id shown selected) and dim (a Set of ids drawn faint, e.g. steps not reached yet in a replay).
  // PG.dpanel(parent, { onBox(id), onHover(id or null) }) → a div.pg-dpanel that grows with its content; clicks on a
  //   box (or any element with data-id) call onBox, pointer moves call onHover.
  PG.dg = ctx => {
    ctx = ctx || {}; const P = ctx.prefix || '';
    const cc = c => (c ? ` pg-c-${c}` : '');
    // each box is a keyboard button (Tab to it, Enter or Space to open its card) named by its own text
    const name = (t1, t2) => esc([t1, t2].filter(t => t != null && t !== '').map(t => String(t).replace(/<[^>]*>/g, '').replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&amp;/g, '&').replace(/&[a-z#0-9]+;/gi, ' ')).join(', '));
    const node = (id, x, y, w, h, c, t1, t2, extra = '') => `<g class="pg-n${cc(c)}${ctx.sel === P + id ? ' on' : ''}${ctx.dim && ctx.dim.has(id) ? ' dim' : ''} ${extra}" data-id="${esc(P + id)}" role="button" aria-label="${name(t1, t2)}"><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6"/>${t2 != null ? `<text x="${x + w / 2}" y="${y + h / 2 - 4}" text-anchor="middle">${t1}</text><text class="s" x="${x + w / 2}" y="${y + h / 2 + 10}" text-anchor="middle">${t2}</text>` : `<text x="${x + w / 2}" y="${y + h / 2 + 4}" text-anchor="middle">${t1}</text>`}</g>`;
    // dash: draw it dashed (a second cue next to color, e.g. a negative weight)
    const edge = (x1, y1, x2, y2, lit, sw, c, dash) => `<path class="pg-e${lit ? ' lit' : ''}" d="M${x1} ${y1} C${(x1 + x2) / 2} ${y1} ${(x1 + x2) / 2} ${y2} ${x2} ${y2}"${sw || c || dash ? ` style="${sw ? `stroke-width:${sw.toFixed(2)};` : ''}${dash ? `stroke-dasharray:${Math.max(4, 2 * (sw || 1)).toFixed(1)} ${Math.max(3, 1.3 * (sw || 1)).toFixed(1)};` : ''}${c ? `stroke:var(--p-${c});opacity:.85` : ''}"` : ''}/>`;
    const lab = (x, y, t, cls = '', anchor = 'middle', c) => `<text class="pg-lb ${cls}" x="${x}" y="${y}" text-anchor="${anchor}"${c ? ` style="fill:var(--p-${c})"` : ''}>${t}</text>`;
    const svg = (H, b, label) => `<svg class="pg-svg" viewBox="0 0 640 ${Math.ceil(H)}" role="group"${label ? ` aria-label="${esc(label)}"` : ''}>${b}</svg>`;
    return { node, edge, lab, svg };
  };
  PG.dpanel = (parent, o) => {
    o = o || {};
    const el = mk(parent, 'div', 'pg-dpanel');
    el.setAttribute('aria-live', 'polite');
    el.addEventListener('click', e => { const g = e.target.closest('[data-id]'); if (g && el.contains(g) && o.onBox) o.onBox(g.getAttribute('data-id'), e); });    el.addEventListener('pointerover', e => { const g = e.target.closest('[data-id]'); if (o.onHover) o.onHover(g && el.contains(g) ? g.getAttribute('data-id') : null); });
    el.addEventListener('pointerleave', () => o.onHover && o.onHover(null));
    return el;
  };
  // a guessing game: PG.guessCard({ question (HTML), options: [[value, label, color]], score: [right, tries] })
  //   → HTML string for the card; the lab puts the hidden answer under it (class pg-ghide) so revealing keeps the height
  PG.guessCard = o => `<div class="pg-guess"><p class="pg-gq">${o.question}</p>${o.options.map(([v, t, c]) => `<button type="button" class="btn" data-guess="${esc(v)}"${c ? ` style="--c:var(--p-${c})"` : ''}>${t}</button>`).join('')}${o.score ? `<p class="pg-note" style="margin-top:.8em">Your score so far: ${o.score[0]} of ${o.score[1]}.</p>` : ''}</div>`;

  /* ---------- resize: call redraw when the stage changes size ---------- */
  PG.onResize = (el, cb) => { let t = 0; const ro = new ResizeObserver(() => { cancelAnimationFrame(t); t = requestAnimationFrame(cb); }); ro.observe(el); return () => ro.disconnect(); };
})();
