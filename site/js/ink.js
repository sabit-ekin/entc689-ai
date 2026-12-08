/* Ink: draw, highlight and erase on top of lecture units.
   Each unit (section) gets its own transparent canvas. Strokes are stored per
   mode ("notes" / "slides") and per unit, in coordinates normalized by the unit's
   width, so they stay attached to the content when the window resizes.
   Colors are stored as CSS token names, so ink follows light/dark theme. */
(function () {
  'use strict';
  const KEY = 'lecture-ink-v1';
  const state = {
    tool: null,          // null | 'pen' | 'hl' | 'eraser'
    color: '--ink-maroon',
    width: 2.5,          // CSS px at the current unit width
    store: {},           // "mode:unitId" -> [stroke]
    undo: [],
    layers: [],          // { unit, canvas, ctx }
    mode: () => 'notes',
    onChange: () => {}
  };

  try { state.store = JSON.parse(localStorage.getItem(KEY) || '{}') || {}; } catch (e) { state.store = {}; }
  const saveNow = () => { clearTimeout(saveT); saveT = 0; try { localStorage.setItem(KEY, JSON.stringify(state.store)); } catch (e) { /* storage unavailable */ } };
  // Writing all the ink to storage takes time once there is a lot of it, so it waits for a pause
  // in the writing: a save between two quick strokes would delay the next pen-down.
  let saveT = 0;
  const save = () => { clearTimeout(saveT); saveT = setTimeout(saveNow, 600); };
  window.addEventListener('pagehide', () => { if (saveT) saveNow(); });
  document.addEventListener('visibilitychange', () => { if (document.hidden && saveT) saveNow(); });
  const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim() || '#500000';
  const keyOf = unit => state.mode() + ':' + unit.dataset.id;
  const strokes = unit => (state.store[keyOf(unit)] = state.store[keyOf(unit)] || []);

  // One stroke at a time across all layers. On a tablet the hand resting on the screen
  // sends its own touch pointers; they must not start, replace or extend the stylus stroke.
  const PEN_KEY = 'lecture-ink-pen';
  let penSeen = false;
  try { penSeen = sessionStorage.getItem(PEN_KEY) === '1'; } catch (e) { /* storage unavailable */ }
  let active = null;   // { L, id, type, cur }
  function dropActive() {   // discard the stroke under way without saving it
    const L = active && active.L;
    active = null;
    if (L) redraw(L);
  }

  function sizeLayer(L) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = L.unit.offsetWidth, h = L.unit.offsetHeight;
    if (!w || !h) return false;
    L.canvas.style.width = w + 'px'; L.canvas.style.height = h + 'px';
    if (L.canvas.width !== Math.round(w * dpr) || L.canvas.height !== Math.round(h * dpr)) {
      L.canvas.width = Math.round(w * dpr); L.canvas.height = Math.round(h * dpr);
    }
    L.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    L.w = w; L.h = h;
    return true;
  }

  function drawStroke(ctx, s, W) {
    if (!s.pts.length) return;
    ctx.save();
    ctx.lineCap = 'round'; ctx.lineJoin = 'round';
    ctx.strokeStyle = css(s.color);
    ctx.lineWidth = s.w * W;
    if (s.tool === 'hl') ctx.globalAlpha = 0.35;
    ctx.beginPath();
    const p = s.pts;
    ctx.moveTo(p[0][0] * W, p[0][1] * W);
    if (p.length === 1) ctx.lineTo(p[0][0] * W + 0.1, p[0][1] * W);
    for (let i = 1; i < p.length - 1; i++) {
      const mx = (p[i][0] + p[i + 1][0]) / 2, my = (p[i][1] + p[i + 1][1]) / 2;
      ctx.quadraticCurveTo(p[i][0] * W, p[i][1] * W, mx * W, my * W);
    }
    if (p.length > 1) ctx.lineTo(p[p.length - 1][0] * W, p[p.length - 1][1] * W);
    ctx.stroke();
    ctx.restore();
  }

  function redraw(L) {
    if (!sizeLayer(L)) return;
    L.ctx.clearRect(0, 0, L.w, L.h);
    strokes(L.unit).forEach(s => drawStroke(L.ctx, s, L.w));
  }
  const redrawAll = () => { state.layers = state.layers.filter(L => L.unit.isConnected); state.layers.forEach(redraw); };

  // distance from point to segment, all normalized
  function segDist(px, py, a, b) {
    const dx = b[0] - a[0], dy = b[1] - a[1], l2 = dx * dx + dy * dy;
    let t = l2 ? ((px - a[0]) * dx + (py - a[1]) * dy) / l2 : 0;
    t = Math.max(0, Math.min(1, t));
    return Math.hypot(px - (a[0] + t * dx), py - (a[1] + t * dy));
  }
  function eraseAt(L, x, y) {
    const list = strokes(L.unit), r = 12 / L.w, removed = [];
    for (let i = list.length - 1; i >= 0; i--) {
      const s = list[i], p = s.pts, rr = r + s.w / 2;
      let hit = p.length === 1 && Math.hypot(x - p[0][0], y - p[0][1]) < rr;
      for (let k = 1; !hit && k < p.length; k++) hit = segDist(x, y, p[k - 1], p[k]) < rr;
      if (hit) { removed.push({ s, i }); list.splice(i, 1); }
    }
    if (removed.length) { state.undo.push({ type: 'erase', key: keyOf(L.unit), removed }); redraw(L); save(); state.onChange(); }
  }

  function attach(unit) {
    const canvas = document.createElement('canvas');
    canvas.className = 'ink-layer';
    canvas.setAttribute('aria-hidden', 'true');
    unit.appendChild(canvas);
    const L = { unit, canvas, ctx: canvas.getContext('2d'), w: 0, h: 0 };
    state.layers.push(L);
    const pt = e => { const r = canvas.getBoundingClientRect(); return [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.width]; };
    const mine = e => active && active.L === L && active.id === e.pointerId;
    canvas.addEventListener('pointerdown', e => {
      if (!state.tool || e.button > 0) return;
      const pen = e.pointerType === 'pen';
      if (pen && !penSeen) { penSeen = true; try { sessionStorage.setItem(PEN_KEY, '1'); } catch (er) { /* private mode */ } }
      // Palm rejection: once a stylus has been used, fingers and palms never draw.
      if (e.pointerType === 'touch' && (penSeen || (e.width || 0) > 40)) { e.preventDefault(); return; }
      if (active) {
        // a stylus that lands while a finger/palm stroke is under way replaces it; anything else is ignored
        if (pen && active.type !== 'pen') dropActive(); else { e.preventDefault(); return; }
      }
      e.preventDefault();
      try { canvas.setPointerCapture(e.pointerId); } catch (er) { /* pointer already gone */ }
      sizeLayer(L);
      const [x, y] = pt(e);
      active = { L, id: e.pointerId, type: e.pointerType, cur: null };
      if (state.tool === 'eraser') { active.cur = { erasing: true }; eraseAt(L, x, y); return; }
      const hl = state.tool === 'hl';
      active.cur = { tool: state.tool, color: hl ? '--ink-hl' : state.color, w: (hl ? 18 : state.width) / L.w, pts: [[x, y]] };
      drawn = 0;
      if (!frame) frame = requestAnimationFrame(paintLive);
    });
    // iPad Safari reads quick touches as taps, double-taps or a text selection and then never sends
    // the pointer events for them, so fast Pencil strokes went missing. Claiming the touch stops that.
    const claim = e => { if (state.tool && e.cancelable) e.preventDefault(); };
    ['touchstart', 'touchmove', 'touchend'].forEach(t => canvas.addEventListener(t, claim, { passive: false }));
    canvas.addEventListener('pointermove', e => {
      if (!mine(e)) return;
      const cur = active.cur;
      let evs = e.getCoalescedEvents ? e.getCoalescedEvents() : [];
      if (!evs.length) evs = [e];
      if (cur.erasing) { evs.forEach(ev => { const [x, y] = pt(ev); eraseAt(L, x, y); }); return; }
      evs.forEach(ev => cur.pts.push(pt(ev)));
      if (!frame) frame = requestAnimationFrame(paintLive);
    });
    // The stroke under way is painted once per frame, and only its new part: repainting every stroke
    // on every pen event could not keep up with fast writing. The highlighter is see-through, so its
    // overlapping pieces would darken: it repaints the slide's ink once per frame instead.
    let frame = 0, drawn = 0;
    function paintLive() {
      frame = 0;
      const cur = active && active.L === L && active.cur;
      if (!cur || cur.erasing) return;
      const W = L.w, p = cur.pts, c = L.ctx;
      if (cur.tool === 'hl') {
        c.clearRect(0, 0, L.w, L.h);
        strokes(unit).forEach(s => drawStroke(c, s, W));
        drawStroke(c, cur, W);
        return;
      }
      if (drawn >= p.length) return;
      c.save();
      c.lineCap = 'round'; c.lineJoin = 'round';
      c.strokeStyle = css(cur.color); c.lineWidth = cur.w * W;
      c.beginPath();
      const a = p[Math.max(0, drawn - 1)];
      c.moveTo(a[0] * W, a[1] * W);
      if (p.length === 1) c.lineTo(a[0] * W + 0.1, a[1] * W);
      for (let i = Math.max(1, drawn); i < p.length; i++) c.lineTo(p[i][0] * W, p[i][1] * W);
      c.stroke();
      c.restore();
      drawn = p.length;
    }
    const end = e => {
      if (!mine(e)) return;
      const cur = active.cur;
      active = null;
      if (frame) { cancelAnimationFrame(frame); frame = 0; }
      if (!cur.erasing && cur.pts.length) {
        strokes(unit).push(cur);
        state.undo.push({ type: 'add', key: keyOf(unit), stroke: cur });
        save(); state.onChange();
      }
      redraw(L);
    };
    canvas.addEventListener('pointerup', end);
    canvas.addEventListener('pointercancel', end);
    canvas.addEventListener('lostpointercapture', end);
    if (window.ResizeObserver) new ResizeObserver(() => redraw(L)).observe(unit);
    redraw(L);
  }

  function setTool(t) {
    state.tool = t;
    document.documentElement.classList.toggle('inking', !!t);
    document.documentElement.dataset.inkTool = t || '';
    state.onChange();
  }

  function undo() {
    const a = state.undo.pop();
    if (!a) return;
    const list = (state.store[a.key] = state.store[a.key] || []);
    if (a.type === 'add') { const i = list.lastIndexOf(a.stroke); if (i >= 0) list.splice(i, 1); }
    else if (a.type === 'erase') a.removed.slice().reverse().forEach(r => list.splice(Math.min(r.i, list.length), 0, r.s));
    else if (a.type === 'clear') a.items.forEach(([k, v]) => (state.store[k] = v));
    save(); redrawAll(); state.onChange();
  }

  // Clear the given units (current slide) or every unit in the current mode.
  function clear(units) {
    const targets = units || state.layers.filter(L => L.unit.isConnected).map(L => L.unit);
    const items = targets.map(u => [keyOf(u), strokes(u).slice()]).filter(([, v]) => v.length);
    if (!items.length) return;
    items.forEach(([k]) => (state.store[k] = []));
    state.undo.push({ type: 'clear', items });
    save(); redrawAll(); state.onChange();
  }

  function count(units) {
    return (units || state.layers.map(L => L.unit)).reduce((n, u) => n + strokes(u).length, 0);
  }

  window.Ink = {
    init(units, opts) {
      Object.assign(state, opts || {});
      units.forEach(attach);
    },
    // Attach layers to newly loaded units, dropping layers whose units left the page.
    attach(units) {
      state.layers = state.layers.filter(L => L.unit.isConnected);
      units.forEach(attach);
    },
    configure(opts) { Object.assign(state, opts || {}); },
    redrawAll, setTool, undo, clear, count,
    get tool() { return state.tool; },
    setColor(c) { state.color = c; state.onChange(); },
    get color() { return state.color; },
    setWidth(w) { state.width = w; state.onChange(); },
    get width() { return state.width; },
    canUndo: () => state.undo.length > 0
  };
})();
