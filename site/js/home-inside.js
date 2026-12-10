/* "What is inside the course" on the home page: eleven features, each with a small animated scene.
   Counts come from data/inside.json (tools/count_inside.py). The features are drawn as a small neural network
   (read, explore, practise, then You); clicking a neuron, or You, plays its scene on the stage beside it.
   Scenes draw from t = 0..1 only, so a scene can be replayed, frozen at its end (reduced motion) or scrubbed. */
(function () {
  const root = document.getElementById('homeInside');
  if (!root) return;
  let host = root;

  /* ---------- tiny SVG helpers ---------- */
  const cl = (v, a = 0, b = 1) => Math.max(a, Math.min(b, v));
  const seg = (t, a, b) => cl((t - a) / (b - a));
  const ez = t => (t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2);
  const f1 = v => Math.round(v * 10) / 10;
  const R = (x, y, w, h, r, c, st = '') => `<rect x="${f1(x)}" y="${f1(y)}" width="${f1(Math.max(0, w))}" height="${f1(Math.max(0, h))}" rx="${r}" class="${c}" ${st}/>`;
  const T = (x, y, s, c, st = '') => `<text x="${f1(x)}" y="${f1(y)}" class="${c}" ${st}>${s}</text>`;
  const Ln = (x1, y1, x2, y2, c, st = '') => `<line x1="${f1(x1)}" y1="${f1(y1)}" x2="${f1(x2)}" y2="${f1(y2)}" class="${c}" ${st}/>`;
  const C = (x, y, r, c, st = '') => `<circle cx="${f1(x)}" cy="${f1(y)}" r="${r}" class="${c}" ${st}/>`;
  const P = (d, c, st = '') => `<path d="${d}" class="${c}" ${st}/>`;
  const op = v => `opacity="${cl(v).toFixed(3)}"`;
  const fill = v => `style="fill:var(--${v})"`;
  const stroke = v => `style="stroke:var(--${v})"`;
  const pts = a => a.map((p, i) => (i ? 'L' : 'M') + f1(p[0]) + ' ' + f1(p[1])).join('');
  const cursor = (x, y, down) => `<g transform="translate(${f1(x)} ${f1(y)}) scale(${down ? 0.86 : 1})">${down ? C(2, 2, 9, 'hi-ring') : ''}${P('M0 0l0 15l4.2-3.6l3 6.4l2.4-1.1l-3-6.3l5.6-.2z', 'hi-cur')}</g>`;
  const draw = (k, len) => `stroke-dasharray="${len}" stroke-dashoffset="${f1(len * (1 - cl(k)))}"`;
  const mulberry = s => () => { s |= 0; s = (s + 0x6d2b79f5) | 0; let t = Math.imul(s ^ (s >>> 15), 1 | s); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  const gauss = r => Math.sqrt(-2 * Math.log(r() + 1e-9)) * Math.cos(2 * Math.PI * r());
  const typed = (s, k) => s.slice(0, Math.round(s.length * cl(k)));
  const xmlEsc = s => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

  /* ---------- the eleven scenes (viewBox 0 0 480 300) ---------- */
  const SC = {};

  SC.notes = t => {
    let s = R(40, 12, 400, 276, 8, 'hi-pg');
    s += T(64, 42, 'Gradient descent', 'hi-th');
    [352, 336, 236].forEach((w, i) => (s += R(64, 56 + i * 13, w * ez(seg(t, 0.03 + i * 0.07, 0.11 + i * 0.07)), 6, 3, 'hi-bar')));
    const e = seg(t, 0.28, 0.38);
    s += `<g ${op(e)}>${R(160, 102, 160, 36, 8, 'hi-soft')}${T(178, 126, 'w ← w −', 'hi-ser')}${T(234, 126, 'η', 'hi-ser hi-tc')}${T(248, 126, '∇L(w)', 'hi-ser')}</g>`;
    [196, 186, 196, 150].forEach((w, i) => (s += R(64, 156 + i * 13, w * ez(seg(t, 0.38 + i * 0.05, 0.45 + i * 0.05)), 6, 3, 'hi-bar')));
    const fg = seg(t, 0.5, 0.6);
    const px = w => 284 + (w + 2) * 32, py = L => 214 - L * 14;
    const curve = []; for (let w = -2; w <= 2.001; w += 0.1) curve.push([px(w), py(w * w)]);
    const w0 = -1.8 * Math.pow(0.7, Math.floor(seg(t, 0.55, 0.95) * 8));
    s += `<g ${op(fg)}>${R(270, 146, 156, 76, 6, 'hi-sk')}${P(pts(curve), 'hi-cs')}${C(px(w0), py(w0 * w0), 5, 'hi-cf')}${T(348, 160, 'L(w)', 'hi-ts hi-mid')}</g>`;
    const ex = seg(t, 0.62, 0.7);
    s += `<g ${op(ex)}>${R(64, 232, 352, 38, 8, 'hi-sk')}${T(78, 255, 'Example 4.2.1 · One step by hand', 'hi-t')}${R(322, 241, 84, 20, 10, 'hi-cf')}${T(364, 255, 'Show solution', 'hi-tw hi-mid')}</g>`;
    const h = ez(seg(t, 0.72, 0.84)), tip = seg(t, 0.85, 0.9);
    s += `<g ${op(tip)}>${R(168, 70, 144, 24, 5, 'hi-tip')}${T(240, 86, 'η is the learning rate', 'hi-tipt hi-mid')}</g>`;
    if (t > 0.7) s += cursor(440 - h * 202, 280 - h * 152, false);
    return s;
  };

  SC.slides = t => {
    const k = ez(seg(t, 0.04, 0.16));
    let s = R(180, 8, 120, 26, 13, 'hi-sk') + R(182 + 56 * k, 10, 60, 22, 11, 'hi-cf');
    s += T(212, 25, 'Notes', k < 0.5 ? 'hi-tw hi-mid' : 'hi-t hi-mid') + T(268, 25, 'Slides', k >= 0.5 ? 'hi-tw hi-mid' : 'hi-t hi-mid');
    s += `<g ${op(1 - 0.45 * k)}>${R(18, 54, 124, 176, 5, 'hi-pg')}${R(28, 66, 70, 7, 2, 'hi-mar')}`;
    for (let i = 0; i < 9; i++) s += R(28, 84 + i * 15, i === 3 ? 60 : 100 - (i % 3) * 12, 5, 2.5, 'hi-bar');
    s += R(40, 128, 70, 12, 3, 'hi-soft') + '</g>';
    s += `<g ${op(k)}>${P('M148 142h24', 'hi-cs')}${P('M168 137l6 5-6 5', 'hi-cs')}</g>`;
    s += R(182, 54, 282, 160, 7, 'hi-pg hi-slide');
    s += T(200, 84, 'Gradient descent', 'hi-th') + Ln(200, 93, 446, 93, 'hi-rule');
    const B = ['Follow the slope downhill', 'The step size η sets the pace', 'Too big a step overshoots'];
    B.forEach((b, i) => { const a = seg(t, 0.26 + i * 0.16, 0.34 + i * 0.16); s += `<g ${op(a)} transform="translate(${f1(12 * (1 - a))} 0)">${C(206, 120 + i * 26, 3.5, 'hi-cf')}${T(218, 124 + i * 26, b, 'hi-t')}</g>`; });
    s += T(452, 206, `${1 + Math.round(seg(t, 0.2, 0.8) * 3) + 4} / 24`, 'hi-ts hi-end');
    s += P('M216 157c30 6 70 4 120 0s60 2 76 1', 'hi-pen', draw(seg(t, 0.78, 0.9), 210));
    ['Speaker notes', 'Pen', 'Print / PDF'].forEach((c, i) => { const a = seg(t, 0.84 + i * 0.04, 0.9 + i * 0.04); s += `<g ${op(a)}>${R(214 + i * 84, 232, 78, 24, 12, 'hi-soft')}${T(253 + i * 84, 248, c, 'hi-ts hi-mid')}</g>`; });
    if (t < 0.2) s += cursor(212 + 56 * k + 10, 26, t > 0.05 && t < 0.12);
    return s;
  };

  SC.examples = t => {
    let s = R(36, 12, 408, 276, 9, 'hi-pg') + R(36, 12, 408, 34, 9, 'hi-soft') + R(36, 36, 408, 10, 0, 'hi-soft');
    s += T(54, 34, 'Example 4.2.1 · One step of gradient descent', 'hi-t hi-b');
    s += T(54, 70, 'The loss is L(w) = w². Start at w = 2 with learning rate η = 0.1.', 'hi-t');
    s += T(54, 89, 'Where is w after one gradient-descent step?', 'hi-t');
    const pressed = t > 0.13 && t < 0.2, btnA = 1 - seg(t, 0.2, 0.26);
    s += `<g ${op(btnA)}>${R(54, 106, 104, 24, 12, 'hi-cf')}${T(106, 122, 'Show solution', 'hi-tw hi-mid')}</g>`;
    const steps = [['1', 'Slope at w = 2:  L′(w) = 2w = 4'], ['2', 'Step downhill:  w − η·L′(w) = 2 − 0.1 × 4']];
    steps.forEach(([n, txt], i) => { const a = seg(t, 0.28 + i * 0.18, 0.36 + i * 0.18); s += `<g ${op(a)} transform="translate(0 ${f1(8 * (1 - a))})">${C(66, 150 + i * 36, 11, 'hi-cf')}${T(66, 154 + i * 36, n, 'hi-tw hi-mid hi-b')}${T(88, 155 + i * 36, txt, 'hi-t')}</g>`; });
    const a = seg(t, 0.66, 0.76);
    s += `<g ${op(a)}>${R(54, 220, 372, 46, 9, 'hi-ans')}${T(70, 241, 'Answer:  w = 1.6', 'hi-t hi-b hi-big')}${T(70, 258, 'The loss falls from 4 to 1.6² = 2.56.', 'hi-ts')}</g>`;
    if (t < 0.24) s += cursor(80 + (1 - ez(seg(t, 0, 0.12))) * 200, 118 + (1 - ez(seg(t, 0, 0.12))) * 120, pressed);
    return s;
  };

  SC.simulations = t => {
    const px = w => 165 + w * 41.5, py = L => 262 - L * 24;
    let s = R(18, 14, 296, 272, 8, 'hi-pg');
    const curve = []; for (let w = -3; w <= 3.001; w += 0.1) curve.push([px(w), py(w * w)]);
    s += Ln(36, 262, 296, 262, 'hi-ax') + P(pts(curve), 'hi-cs') + T(36, 34, 'loss L(w) = w²', 'hi-ts');
    const B = t >= 0.55, eta = B ? 0.15 + 0.8 * ez(seg(t, 0.55, 0.62)) : 0.5 - 0.35 * ez(seg(t, 0.02, 0.12));
    const run = B ? seg(t, 0.63, 0.98) : seg(t, 0.15, 0.48);
    const fac = B ? 1 - 2 * 0.95 : 1 - 2 * 0.15, n = Math.floor(run * 10);
    const path = []; let w = -2.6; for (let k = 0; k <= n; k++) { path.push([px(w), py(w * w)]); w *= fac; }
    const fade = B ? 1 : 1 - seg(t, 0.5, 0.55);
    s += `<g ${op(fade)}>${P(pts(path), 'hi-step')}${path.map(p => C(p[0], p[1], 3, 'hi-cf', 'opacity=".45"')).join('')}`;
    const last = path[path.length - 1]; s += C(last[0], last[1], 8, 'hi-cf') + '</g>';
    const wl = -2.6 * Math.pow(fac, n);
    s += R(326, 14, 140, 272, 8, 'hi-pg');
    s += T(340, 44, 'learning rate η', 'hi-ts') + T(452, 44, eta.toFixed(2), 'hi-t hi-end hi-b hi-tc');
    s += R(340, 58, 112, 5, 2.5, 'hi-sk') + R(340, 58, 112 * eta, 5, 2.5, 'hi-cf') + C(340 + 112 * eta, 60.5, 8, 'hi-cf');
    s += R(340, 80, 54, 24, 12, 'hi-cf') + T(367, 96, 'Run', 'hi-tw hi-mid hi-b') + R(400, 80, 52, 24, 12, 'hi-out') + T(426, 96, 'Reset', 'hi-t hi-mid');
    s += R(340, 120, 54, 52, 6, 'hi-sk') + T(367, 146, String(n), 'hi-tm hi-mid hi-big') + T(367, 162, 'step', 'hi-ts hi-mid');
    s += R(400, 120, 52, 52, 6, 'hi-sk') + T(426, 146, (wl * wl).toFixed(2), 'hi-tm hi-mid hi-big') + T(426, 162, 'loss', 'hi-ts hi-mid');
    s += `<g ${op(seg(t, 0.3, 0.38) * (1 - seg(t, 0.5, 0.55)))}>${T(340, 204, 'Small step:', 'hi-t hi-b')}${T(340, 222, 'slides smoothly', 'hi-t')}${T(340, 240, 'to the bottom.', 'hi-t')}</g>`;
    s += `<g ${op(seg(t, 0.78, 0.86))}>${T(340, 204, 'Big step:', 'hi-t hi-b')}${T(340, 222, 'jumps across and', 'hi-t')}${T(340, 240, 'zig-zags down.', 'hi-t')}</g>`;
    if (t < 0.15) s += cursor(340 + 112 * eta, 62, t < 0.12);
    else if (t > 0.52 && t < 0.64) s += cursor(340 + 112 * eta, 62, t < 0.62);
    return s;
  };

  const HEART = (i, j, n) => { const u = (i / (n - 1) - 0.5) * 2.6, v = -(j / (n - 1) - 0.5) * 2.6 + 0.15; const q = u * u + v * v - 1; return q * q * q - u * u * v * v * v < 0 ? 1 : 0; };
  const NOISE = (() => { const r = mulberry(7), a = []; for (let i = 0; i < 256; i++) a.push(r()); return a; })();
  const denoise = (x0, y0, n, cell, a, gap = 1) => { let s = ''; for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) { const tgt = HEART(i, j, n), nz = NOISE[(j * 16 + i) % 256], v = a * tgt + (1 - a) * nz; s += R(x0 + i * cell, y0 + j * cell, cell - gap, cell - gap, 1, 'hi-cf', `fill-opacity="${(0.08 + 0.92 * v).toFixed(2)}"`); } return s; };
  SC.animations = t => {
    const a = ez(seg(t, 0.06, 0.86));
    let s = R(16, 14, 220, 272, 8, 'hi-pg') + denoise(30, 40, 16, 12, a) + T(126, 270, 'step ' + Math.round(50 * (1 - a)) + ' of 50', 'hi-tm hi-mid');
    s += R(248, 14, 216, 272, 8, 'hi-pg') + T(264, 42, 'Noise to picture, step by step', 'hi-t hi-b');
    s += Ln(266, 70, 446, 70, 'hi-ax') + R(266, 67, 180 * a, 6, 3, 'hi-cf') + C(266 + 180 * a, 70, 7, 'hi-cf');
    for (let k = 0; k <= 5; k++) s += Ln(266 + k * 36, 78, 266 + k * 36, 84, 'hi-ax');
    [0, 0.34, 0.67, 1].forEach((lv, i) => { const on = Math.abs(a - lv) < 0.17 || (i === 3 && a > 0.9); s += R(262 + i * 48, 100, 44, 44, 4, on ? 'hi-soft hi-on' : 'hi-sk'); s += denoise(264 + i * 48 + 2, 104, 8, 4.5, lv, 0.6); });
    s += T(266, 164, 'noisy', 'hi-ts') + T(446, 164, 'clean', 'hi-ts hi-end');
    const btn = (x, w, lbl, primary) => R(x, 186, w, 26, 13, primary ? 'hi-cf' : 'hi-out') + T(x + w / 2, 203, lbl, (primary ? 'hi-tw' : 'hi-t') + ' hi-mid hi-b');
    s += btn(264, 60, '‹ Back', false) + btn(330, 60, 'Next ›', false) + btn(396, 56, '↻ Replay', t > 0.9);
    s += T(264, 240, 'Starts when you scroll to it.', 'hi-ts') + T(264, 258, 'Replay it, or step through.', 'hi-ts');
    return s;
  };

  const MINI = [
    { n: 'Momentum descent', g: (x, y, ph) => { const a = []; for (let i = 0; i <= 30; i++) a.push([x + 8 + i * 3.8, y + 30 + 18 * Math.sin(i / 4 + ph)]); return P(pts(a), '', stroke('p-teal') + ' fill="none" stroke-width="2.4"'); } },
    { n: 'Attention heatmap', g: (x, y, ph) => { let s = ''; for (let j = 0; j < 4; j++) for (let i = 0; i < 6; i++) s += R(x + 10 + i * 19, y + 8 + j * 13, 17, 11, 2, '', fill('p-purple') + ` fill-opacity="${(0.15 + 0.85 * (0.5 + 0.5 * Math.sin(i * 0.9 + j * 1.7 + ph))).toFixed(2)}"`); return s; } },
    { n: 'k-means clustering', g: (x, y, ph) => { let s = ''; const cs = [[30, 20, 'p-orange'], [80, 40, 'p-teal'], [96, 14, 'p-purple']]; const r = mulberry(3); cs.forEach(([cx, cy, col]) => { for (let k = 0; k < 7; k++) s += C(x + cx + gauss(r) * 8, y + cy + gauss(r) * 6, 2.6, '', fill(col)); s += C(x + cx + 6 * Math.cos(ph), y + cy + 4 * Math.sin(ph), 5, '', fill(col) + ' stroke="var(--surface)" stroke-width="1.5"'); }); return s; } },
    { n: 'Neural network', g: (x, y, ph) => { const L = [[3, 20], [4, 64], [2, 108]]; let s = ''; const node = (l, k) => [x + L[l][1], y + 8 + (k + 0.5) * (48 / L[l][0])]; for (let l = 0; l < 2; l++) for (let a = 0; a < L[l][0]; a++) for (let b = 0; b < L[l + 1][0]; b++) { const p = node(l, a), q = node(l + 1, b); s += Ln(p[0], p[1], q[0], q[1], 'hi-ax'); } const k = (ph / (2 * Math.PI)) % 1, l = k < 0.5 ? 0 : 1, u = (k % 0.5) * 2; const p = node(l, 1 % L[l][0]), q = node(l + 1, 0); s += C(p[0] + (q[0] - p[0]) * u, p[1] + (q[1] - p[1]) * u, 3.5, '', fill('p-gold')); for (let l2 = 0; l2 < 3; l2++) for (let a = 0; a < L[l2][0]; a++) { const n = node(l2, a); s += C(n[0], n[1], 4.5, '', fill('p-blue')); } return s; } },
    { n: 'Decision boundary', g: (x, y, ph) => { let s = ''; const r = mulberry(11); for (let k = 0; k < 9; k++) s += C(x + 30 + gauss(r) * 10, y + 22 + gauss(r) * 8, 2.6, '', fill('p-blue')); for (let k = 0; k < 9; k++) s += C(x + 94 + gauss(r) * 10, y + 40 + gauss(r) * 8, 2.6, '', fill('p-orange')); const an = 1.2 + 0.25 * Math.sin(ph), cx = x + 62, cy = y + 31; s += Ln(cx - 40 * Math.cos(an), cy - 40 * Math.sin(an), cx + 40 * Math.cos(an), cy + 40 * Math.sin(an), '', 'stroke="var(--ink)" stroke-width="1.6" stroke-dasharray="4 3"'); return s; } },
    { n: 'Sampling a distribution', g: (x, y, ph) => { let s = ''; for (let i = 0; i < 10; i++) { const m = Math.exp(-Math.pow((i - 4.5) / 2.2, 2)), h = 6 + 40 * m * (0.75 + 0.25 * Math.sin(ph + i)); s += R(x + 12 + i * 10.5, y + 54 - h, 8, h, 1.5, '', fill('p-green')); } return s; } }
  ];
  SC.interactives = t => {
    const ph = t * Math.PI * 4;
    let s = '';
    ['All', '1', '3', '4', '5', '7', '11', '12', '13'].forEach((c, i) => { const on = i === 0; s += R(18 + i * 36 + (i ? 14 : 0), 8, i ? 30 : 42, 20, 10, on ? 'hi-cf' : 'hi-out') + T(18 + i * 36 + (i ? 29 : 21), 22, c, (on ? 'hi-tw' : 'hi-t') + ' hi-mid'); });
    const hot = Math.min(5, Math.floor(seg(t, 0.05, 0.95) * 6));
    MINI.forEach((m, i) => {
      const x = 16 + (i % 3) * 152, y = 52 + Math.floor(i / 3) * 122, on = i === hot;
      s += R(x + 6, y, 58, 11, 2, '', fill('p-blue')) + T(x + 35, y + 8.5, 'INTERACTIVE', 'hi-tab hi-mid');
      s += R(x, y + 10, 144, 104, 8, '', `style="fill:var(--p-blue-soft);stroke:var(--p-blue);stroke-width:${on ? 3 : 1.4}px"`);
      s += m.g(x + 10, y + 18, ph + i) + T(x + 72, y + 104, m.n, 'hi-ts hi-mid');
    });
    return s;
  };

  const PG = (() => { const r = mulberry(21), A = [], B = []; for (let i = 0; i < 26; i++) A.push([-0.8 + gauss(r) * 0.5, -0.5 + gauss(r) * 0.5]); for (let i = 0; i < 26; i++) B.push([0.8 + gauss(r) * 0.5, 0.6 + gauss(r) * 0.5]); return { A, B }; })();
  const TH1 = Math.atan2(1.1, 1.6), TH0 = TH1 - 1.9;
  const acc = th => { const n = [Math.cos(th), Math.sin(th)]; let ok = 0; PG.A.forEach(p => (ok += n[0] * p[0] + n[1] * p[1] < 0)); PG.B.forEach(p => (ok += n[0] * p[0] + n[1] * p[1] >= 0)); return ok / (PG.A.length + PG.B.length); };
  const halfPlane = (poly, n) => { const out = [], d = p => n[0] * p[0] + n[1] * p[1]; for (let i = 0; i < poly.length; i++) { const p = poly[i], q = poly[(i + 1) % poly.length], dp = d(p), dq = d(q); if (dp >= 0) out.push(p); if ((dp >= 0) !== (dq >= 0)) { const u = dp / (dp - dq); out.push([p[0] + u * (q[0] - p[0]), p[1] + u * (q[1] - p[1])]); } } return out; };
  SC.playgrounds = t => {
    let s = R(10, 10, 460, 280, 9, 'hi-pg') + R(10, 10, 460, 32, 9, 'hi-mar') + R(10, 32, 460, 10, 0, 'hi-mar');
    const tabs = ['Data', 'Model', 'Train', 'Inspect', 'Your data'], at = t < 0.14 ? 0 : t < 0.86 ? 2 : 3;
    let tx = 26; tabs.forEach((n, i) => { const w = n.length * 7 + 18; s += T(tx + w / 2, 31, n, 'hi-onm hi-mid hi-b', i === at ? '' : 'opacity=".7"'); if (i === at) s += R(tx + 4, 36, w - 8, 3, 1.5, 'hi-onmf'); tx += w + 6; });
    s += T(24, 66, 'Dataset', 'hi-ts') + R(24, 72, 112, 22, 6, 'hi-sk') + T(32, 87, 'Two blobs ▾', 'hi-t');
    s += T(24, 114, 'Model', 'hi-ts') + R(24, 120, 112, 22, 6, 'hi-sk') + T(32, 135, 'Logistic ▾', 'hi-t');
    s += T(24, 162, 'learning rate', 'hi-ts') + R(24, 172, 112, 4, 2, 'hi-sk') + C(24 + 112 * 0.4, 174, 6, 'hi-cf');
    s += T(24, 198, 'noise', 'hi-ts') + R(24, 208, 112, 4, 2, 'hi-sk') + C(24 + 112 * 0.25, 210, 6, 'hi-cf');
    const train = t > 0.14 && t < 0.86;
    s += R(24, 234, 112, 26, 13, train ? 'hi-out' : 'hi-cf') + T(80, 251, train ? '❚❚ Pause' : '▶ Train', (train ? 'hi-t' : 'hi-tw') + ' hi-mid hi-b');
    const p = ez(seg(t, 0.16, 0.84)), th = TH0 + (TH1 - TH0) * p, n = [Math.cos(th), Math.sin(th)];
    const X = v => 250 + v * 52, Y = v => 168 - v * 52;
    s += R(148, 52, 204, 230, 6, 'hi-sk');
    const reg = halfPlane([[-1.96, -2.15], [1.96, -2.15], [1.96, 2.15], [-1.96, 2.15]], n);
    if (reg.length > 2) s += P(pts(reg.map(q => [X(q[0]), Y(q[1])])) + 'Z', '', fill('p-orange-soft'));
    const reg2 = halfPlane([[-1.96, -2.15], [1.96, -2.15], [1.96, 2.15], [-1.96, 2.15]], [-n[0], -n[1]]);
    if (reg2.length > 2) s += P(pts(reg2.map(q => [X(q[0]), Y(q[1])])) + 'Z', '', fill('p-blue-soft'));
    PG.A.forEach(q => (s += C(X(q[0]), Y(q[1]), 3.6, '', fill('p-blue')))); PG.B.forEach(q => (s += C(X(q[0]), Y(q[1]), 3.6, '', fill('p-orange'))));
    s += Ln(X(-2.2 * -n[1]), Y(-2.2 * n[0]), X(2.2 * -n[1]), Y(2.2 * n[0]), '', 'stroke="var(--ink)" stroke-width="2" stroke-dasharray="5 4"');
    s += R(362, 52, 98, 230, 6, 'hi-sk');
    const a = acc(th);
    s += T(411, 76, 'accuracy', 'hi-ts hi-mid') + T(411, 104, Math.round(a * 100) + '%', 'hi-tm hi-mid hi-huge');
    s += T(411, 128, 'epoch ' + Math.round(p * 60), 'hi-ts hi-mid');
    const hist = []; for (let i = 0; i <= 40; i++) { const pi = (i / 40) * p; hist.push([372 + (i / 40) * 78 * (p || 0.001) / (p || 1), 262 - acc(TH0 + (TH1 - TH0) * pi) * 100]); }
    s += Ln(372, 262, 450, 262, 'hi-ax') + Ln(372, 152, 372, 262, 'hi-ax') + (p > 0 ? P(pts(hist.map((h, i) => [372 + (i / 40) * 78 * p, h[1]])), 'hi-cs') : '');
    return s;
  };

  const ATL = [
    { r: 'Modern AI', d: [['Transformers', 'p-purple'], ['Generative', 'p-rose'], ['Agents', 'p-teal']] },
    { r: 'Deep learning', d: [['Neural nets', 'p-orange'], ['Vision', 'p-blue'], ['Sequences', 'p-rose']] },
    { r: 'Machine learning', d: [['Supervised', 'p-green'], ['Unsupervised', 'p-purple'], ['Evaluation', 'p-slate']] },
    { r: 'Foundations', d: [['Linear algebra', 'p-blue'], ['Probability', 'p-teal'], ['Optimization', 'p-gold']] }
  ];
  const dotXY = (row, col, k) => { const r = mulberry(row * 10 + col + 1); let p; for (let i = 0; i <= k; i++) p = [118 + col * 120 + 14 + r() * 84, 54 + row * 60 + 22 + r() * 24]; return p; };
  const PATH = [[3, 0, 2], [3, 1, 1], [2, 1, 3], [1, 0, 0], [0, 0, 1], [0, 1, 3]];
  SC.atlas = t => {
    let s = T(240, 28, 'One of 12 guided paths: from linear algebra to generative AI', 'hi-ts hi-mid');
    ATL.forEach((row, ri) => {
      s += T(108, 54 + ri * 60 + 33, row.r, 'hi-ts hi-end hi-b');
      row.d.forEach(([nm, col], ci) => {
        const x = 118 + ci * 120, y = 54 + ri * 60;
        s += R(x, y, 112, 52, 7, '', `style="fill:var(--${col}-soft);stroke:var(--${col});stroke-width:1.3px"`) + T(x + 8, y + 14, nm, 'hi-tiny', fill(col));
        for (let k = 0; k < 5; k++) { const q = dotXY(ri, ci, k); s += C(q[0], q[1], 2.6, '', fill(col) + ' opacity=".55"'); }
      });
    });
    const P2 = PATH.map(([r, c, k]) => dotXY(r, c, k));
    let len = 0; for (let i = 1; i < P2.length; i++) len += Math.hypot(P2[i][0] - P2[i - 1][0], P2[i][1] - P2[i - 1][1]);
    const k = ez(seg(t, 0.08, 0.88));
    s += P(pts(P2), '', `style="stroke:var(--maroon-ink)" fill="none" stroke-width="2.6" stroke-linecap="round" ${draw(k, f1(len))}`);
    let acc2 = 0, head = P2[0];
    for (let i = 0; i < P2.length; i++) {
      if (i) { const d = Math.hypot(P2[i][0] - P2[i - 1][0], P2[i][1] - P2[i - 1][1]); if (acc2 + d <= k * len) head = P2[i]; else if (acc2 <= k * len) { const u = (k * len - acc2) / d; head = [P2[i - 1][0] + u * (P2[i][0] - P2[i - 1][0]), P2[i - 1][1] + u * (P2[i][1] - P2[i - 1][1])]; } acc2 += d; }
      const reached = acc2 <= k * len + 0.5;
      s += C(P2[i][0], P2[i][1], reached ? 5.5 : 3, '', reached ? 'style="fill:var(--maroon-ink);stroke:var(--surface);stroke-width:1.5px"' : 'opacity="0"');
    }
    s += C(head[0], head[1], 9, '', 'style="fill:var(--maroon-ink)" opacity=".25"');
    return s;
  };

  const CODE = ['import numpy as np', 'w, eta = 2.0, 0.1', 'for step in range(20):', '    w -= eta * 2 * w   # slope of w²', 'print(round(w, 4))'];
  SC.python = t => {
    let s = R(14, 12, 452, 166, 8, 'hi-sk') + R(14, 12, 6, 166, 3, '', fill('py-blue'));
    s += T(34, 34, 'Python', 'hi-t hi-b', fill('py-blue'));
    const down = t > 0.5 && t < 0.56;
    s += R(390, 20, 64, 22, 11, '', fill('py-blue') + (down ? ' opacity=".75"' : '')) + T(422, 35, '▶ Run', 'hi-tw hi-mid hi-b');
    const total = CODE.join('').length; let used = 0; const k = seg(t, 0.03, 0.46) * total;
    CODE.forEach((ln, i) => { const n = cl(k - used, 0, ln.length); used += ln.length; const shown = ln.slice(0, Math.round(n)); const ci = shown.indexOf('#'); s += T(34, 64 + i * 22, ci < 0 ? xmlEsc(shown) : xmlEsc(shown.slice(0, ci)) + `<tspan class="hi-cm">${xmlEsc(shown.slice(ci))}</tspan>`, 'hi-tm'); });
    if (t < 0.5) { let li = 0, rem = k; while (li < CODE.length - 1 && rem > CODE[li].length) { rem -= CODE[li].length; li++; } s += R(34 + Math.min(rem, CODE[li].length) * 7.2, 52 + li * 22, 2, 15, 0, 'hi-caret'); }
    if (t > 0.44 && t < 0.58) s += cursor(424, 33, down);
    const o = seg(t, 0.58, 0.64);
    s += `<g ${op(o)}>${R(14, 188, 206, 100, 8, 'hi-pg')}${T(28, 210, 'Output', 'hi-ts')}${T(28, 236, '0.0231', 'hi-tm hi-big')}</g>`;
    const tst = seg(t, 0.84, 0.9);
    s += `<g ${op(tst)}>${R(28, 252, 178, 24, 12, 'hi-ans')}${T(117, 268, '✓ 3 of 3 tests passed', 'hi-t hi-mid hi-b hi-good')}</g>`;
    const g = seg(t, 0.62, 0.84);
    const curve = []; for (let i = 0; i <= 20; i++) curve.push([246 + i * 10.4, 272 - 2 * Math.pow(0.8, i) * 36]);
    s += `<g ${op(o)}>${R(230, 188, 236, 100, 8, 'hi-pg')}${Ln(246, 272, 456, 272, 'hi-ax')}${Ln(246, 198, 246, 272, 'hi-ax')}${T(254, 208, 'w after each step', 'hi-ts')}</g>`;
    s += P(pts(curve.slice(0, Math.max(1, Math.round(g * 21)))), 'hi-cs', 'style="stroke:var(--py-blue)"');
    return s;
  };

  SC.practice = t => {
    let s = R(74, 30, 340, 222, 10, 'hi-pg', 'opacity=".45"') + R(66, 22, 348, 226, 10, 'hi-pg', 'opacity=".7"');
    const card = (dx, q, kind, body) => `<g transform="translate(${f1(dx)} 0)">${R(56, 14, 364, 236, 10, 'hi-pg hi-card')}${T(76, 42, q, 'hi-ts hi-b')}${R(300, 28, 104, 20, 10, 'hi-soft')}${T(352, 42, kind, 'hi-ts hi-mid')}${body}</g>`;
    const dx1 = -520 * ez(seg(t, 0.7, 0.82));
    const pick = t > 0.36, why = seg(t, 0.42, 0.5);
    let b = T(76, 80, 'A larger learning rate always makes', 'hi-t hi-big') + T(76, 102, 'training faster.', 'hi-t hi-big');
    b += R(76, 122, 150, 34, 8, 'hi-out') + T(151, 144, 'True', 'hi-t hi-mid hi-b');
    b += R(240, 122, 150, 34, 8, pick ? 'hi-ans' : 'hi-out') + T(315, 144, pick ? '✓ False' : 'False', 'hi-t hi-mid hi-b' + (pick ? ' hi-good' : ''));
    b += `<g ${op(why)}>${T(76, 184, 'Right. Past a point each step overshoots the', 'hi-t')}${T(76, 203, 'minimum, and training slows down or diverges.', 'hi-t')}${T(76, 232, 'First try: full credit', 'hi-ts hi-good hi-b')}</g>`;
    if (dx1 > -500) s += card(dx1, 'Question 3 of 10', 'True or false', b);
    const dx2 = 520 * (1 - ez(seg(t, 0.74, 0.9)));
    if (t > 0.74) { let b2 = T(76, 80, 'Put the steps of one training loop', 'hi-t hi-big') + T(76, 102, 'in order.', 'hi-t hi-big'); ['compute the loss', 'compute the gradient', 'update the weights'].forEach((x, i) => (b2 += R(76, 120 + i * 34, 300, 28, 6, 'hi-sk') + T(90, 139 + i * 34, '⋮⋮  ' + x, 'hi-tm'))); s += card(dx2, 'Question 4 of 10', 'Put in order', b2); }
    if (t > 0.2 && t < 0.42) s += cursor(260 + (1 - ez(seg(t, 0.2, 0.32))) * 120, 132 + (1 - ez(seg(t, 0.2, 0.32))) * 110, t > 0.33 && t < 0.4);
    const done = 2 + (t > 0.38 ? 1 : 0);
    for (let i = 0; i < 10; i++) s += C(150 + i * 20, 276, 6, i < done ? 'hi-gd' : i === done ? 'hi-cf' : 'hi-dot');
    return s;
  };

  SC.questions = t => {
    let s = R(12, 12, 250, 276, 9, 'hi-pg');
    s += R(26, 24, 132, 20, 10, 'hi-soft') + T(92, 38, 'Class poll · predict first', 'hi-ts hi-mid hi-b');
    s += T(26, 66, 'Which step size makes w zig-zag?', 'hi-t hi-b');
    const opts = [['A', 'η = 0.05', 3], ['B', 'η = 0.30', 7], ['C', 'η = 0.95', 21], ['D', 'η = 0.45', 5]], tot = 36;
    const g = ez(seg(t, 0.12, 0.56)), rev = t > 0.62;
    opts.forEach(([l, o, v], i) => {
      const y = 86 + i * 44, good = rev && l === 'C', w = 140 * (v / 21) * g;
      s += T(26, y + 14, `${l}  ${o}`, 'hi-t' + (good ? ' hi-b hi-good' : ''));
      s += R(26, y + 21, 140, 12, 6, 'hi-sk') + R(26, y + 21, w, 12, 6, good ? 'hi-gd' : rev ? 'hi-dim' : 'hi-cf');
      s += T(174, y + 31, String(Math.round(v * g)), 'hi-tm');
      if (good) s += T(204, y + 31, '✓', 'hi-t hi-b hi-good');
    });
    s += T(26, 276, Math.round(tot * g) + ' votes', 'hi-ts');
    s += R(274, 12, 194, 276, 9, 'hi-pg') + T(288, 38, 'Step size', 'hi-th hi-sm');
    const hl = seg(t, 0.56, 0.62);
    for (let i = 0; i < 7; i++) { const y = 54 + i * 15; if (i === 3) s += R(284, y - 4, 172, 14, 3, 'hi-soft', op(hl)); s += R(288, y, i === 6 ? 90 : 160 - (i % 2) * 18, 6, 3, 'hi-bar'); }
    const bq = seg(t, 0.62, 0.7);
    s += `<g ${op(bq)}>${P('M300 178h150a8 8 0 0 1 8 8v52a8 8 0 0 1-8 8H322l-12 12v-12h-10a8 8 0 0 1-8-8v-52a8 8 0 0 1 8-8z', 'hi-cf')}${C(300, 108, 6, 'hi-cf')}${Ln(300, 114, 300, 178, 'hi-cs', 'stroke-dasharray="3 3"')}</g>`;
    s += T(304, 204, typed('Why does a big step', seg(t, 0.7, 0.8)), 'hi-tw hi-b') + T(304, 224, typed('zig-zag instead of', seg(t, 0.8, 0.88)), 'hi-tw hi-b') + T(304, 244, typed('converging?', seg(t, 0.88, 0.94)), 'hi-tw hi-b');
    s += `<g ${op(seg(t, 0.94, 0.98))}>${T(288, 278, 'Pinned to this paragraph', 'hi-ts')}</g>`;
    return s;
  };

  /* You: the three layers flow into you, and the site keeps your progress in this browser */
  SC.you = t => {
    let s = R(10, 22, 212, 256, 10, 'hi-soft', 'opacity=".55"');
    const L = [['Read', 'p-slate', 70], ['Explore', 'p-teal', 150], ['Practise', 'p-rose', 230]], cx = 168, cy = 150, r = 38, circ = 2 * Math.PI * r;
    L.forEach(([n, col, y], k) => {
      s += Ln(98, y, cx - r * 0.95, cy + (y - cy) * 0.35, 'hi-ax');
      s += R(20, y - 14, 78, 28, 14, 'hi-pg', stroke(col)) + T(59, y + 4.5, n, 'hi-ts hi-mid hi-b', fill(col));
      for (let j = 0; j < 2; j++) { const u = seg(t, 0.06 + 0.1 * k + 0.3 * j, 0.24 + 0.1 * k + 0.3 * j); if (u > 0 && u < 1) { const e = ez(u); s += C(98 + (cx - r * 0.95 - 98) * e, y + (cy + (y - cy) * 0.35 - y) * e, 5, '', fill(col)); } }
    });
    const g = ez(seg(t, 0.1, 0.7));
    s += C(cx, cy, r, 'hi-pg') + `<circle cx="${cx}" cy="${cy}" r="${r}" class="hi-cs" style="stroke-width:5px" stroke-dasharray="${f1(circ)}" stroke-dashoffset="${f1(circ * (1 - g))}" transform="rotate(-90 ${cx} ${cy})"/>`;
    s += T(cx, cy + 6, 'You', 'hi-th hi-mid') + T(cx, 210, 'your pace,', 'hi-ts hi-mid') + T(cx, 224, 'your path', 'hi-ts hi-mid');
    s += R(234, 22, 236, 256, 10, 'hi-pg') + T(250, 50, 'Your progress', 'hi-th hi-sm') + T(250, 68, 'kept in this browser', 'hi-ts');
    [['Sections read', 'p-slate', 23, 91], ['Exercises passed', 'py-blue', 14, 96], ['Practice sets done', 'p-rose', 9, 91]].forEach(([n, col, v, of], k) => {
      const y = 100 + k * 44, u = ez(seg(t, 0.3 + 0.1 * k, 0.62 + 0.1 * k));
      s += T(250, y, n, 'hi-t') + T(454, y, `${Math.round(v * u)} / ${of}`, 'hi-tm hi-end');
      s += R(250, y + 9, 204, 8, 4, 'hi-sk') + R(250, y + 9, (204 * v * u) / of, 8, 4, '', fill(col));
    });
    const a = seg(t, 0.8, 0.9);
    s += `<g ${op(a)}>${T(250, 236, '✓ Pen notes and edited code kept too', 'hi-ts')}${R(250, 248, 28, 16, 8, 'hi-gd')}${C(270, 256, 6, 'hi-pg')}${T(286, 260, 'On · switch off any time', 'hi-ts')}</g>`;
    return s;
  };

  /* ---------- feature list ---------- */
  const ICON = {
    notes: '<path d="M6 3h9l4 4v14H6z"/><path d="M9 11h7M9 15h7"/>',
    slides: '<rect x="3" y="5" width="18" height="12" rx="1.5"/><path d="M12 17v3M8 21h8"/>',
    examples: '<path d="M9 18h6M10 21h4"/><path d="M12 3a6 6 0 0 0-3.5 10.9c.6.5 1 1.2 1 2.1h5c0-.9.4-1.6 1-2.1A6 6 0 0 0 12 3z"/>',
    simulations: '<path d="M4 7h16M4 12h16M4 17h16"/><circle cx="9" cy="7" r="2"/><circle cx="15" cy="12" r="2"/><circle cx="7" cy="17" r="2"/>',
    animations: '<circle cx="12" cy="12" r="9"/><path d="M10 8.5l5 3.5-5 3.5z"/>',
    interactives: '<rect x="3" y="3" width="8" height="8" rx="1.5"/><rect x="13" y="3" width="8" height="8" rx="1.5"/><rect x="3" y="13" width="8" height="8" rx="1.5"/><rect x="13" y="13" width="8" height="8" rx="1.5"/>',
    playgrounds: '<path d="M9 3h6M10 3v6l-5 9a2 2 0 0 0 1.8 3h10.4a2 2 0 0 0 1.8-3l-5-9V3"/><path d="M7.5 15h9"/>',
    atlas: '<path d="M3 6l6-2 6 2 6-2v14l-6 2-6-2-6 2z"/><path d="M9 4v14M15 6v14"/>',
    python: '<path d="M8 8l-4 4 4 4M16 8l4 4-4 4M13.5 6l-3 12"/>',
    practice: '<rect x="4" y="4" width="16" height="16" rx="2"/><path d="M8 12l3 3 5-6"/>',
    questions: '<path d="M4 5h16v11H9l-5 4z"/><path d="M10 9.3a2 2 0 1 1 2.6 1.9c-.4.2-.6.5-.6 1v.6M12 14.6v.1"/>'
  };
  const fmt = n => Number(n).toLocaleString('en-US');
  const FEATS = c => [
    { k: 'notes', g: 'Read', col: 'p-slate', name: 'Notes', n: c.sections, unit: 'sections of notes', desc: 'Written like a textbook: equations whose symbols explain themselves on hover, figures, margin notes and references.', href: '#lecture-4-2', go: 'Read section 4.2' },
    { k: 'slides', g: 'Read', col: 'p-purple', name: 'Slides', n: c.slides, unit: 'slides', desc: 'Every section is also a slide deck from the same source, with step-by-step reveals, speaker notes, a pen and print to PDF.', href: '#lecture-4-2-slides', go: 'Open 4.2 as slides' },
    { k: 'examples', g: 'Read', col: 'p-gold', name: 'Examples', n: c.examples, unit: 'worked examples', desc: 'Try the problem first, then reveal the solution one step at a time. Every number is computed.', href: '#lecture-4-2', go: 'See a worked example' },
    { k: 'simulations', g: 'Explore', col: 'p-teal', name: 'Simulations', n: c.simulations, unit: 'simulations', desc: 'Playgrounds inside the sections: set the knobs, press Run and ask "what happens if…".', href: '#lecture-4-2', go: 'Try one in 4.2' },
    { k: 'animations', g: 'Explore', col: 'p-orange', name: 'Animations', n: c.animations, unit: 'animated explainers', desc: 'One idea shown in motion. They start when you scroll to them, and you can step through or replay them.', href: '#lecture-1-2', go: 'Watch the history of AI' },
    { k: 'interactives', g: 'Explore', col: 'p-blue', name: 'Interactives', n: c.interactives, unit: 'interactive figures', desc: 'Every simulation and animation in the course, listed by chapter on one page.', href: '#lab', go: 'Browse them all' },
    { k: 'playgrounds', g: 'Explore', col: 'maroon-ink', soft: 'maroon-soft', name: 'Playgrounds', n: c.playgrounds, unit: 'full-page labs', desc: `Larger labs: pick a dataset or bring your own, choose a model, train it and look inside. ${c.playgrounds_open} are open now${c.playgrounds > c.playgrounds_open ? `, ${c.playgrounds - c.playgrounds_open} more are coming soon` : ''}.`, href: '#playgrounds', go: 'Open the Playgrounds' },
    { k: 'atlas', g: 'Explore', col: 'p-green', name: 'AI Atlas', n: c.concepts, unit: 'concepts on one map', desc: `A study map of the whole field, from the math underneath to modern AI, with ${c.paths} guided paths through it.`, href: 'atlas.html', go: 'Open the AI Atlas' },
    { k: 'python', g: 'Practise', col: 'py-blue', soft: 'py-soft', name: 'Python', n: c.cells, unit: 'runnable Python cells', desc: `Real Python with NumPy and scikit-learn, running in your browser. Plus ${c.exercises} exercises that check your code.`, href: '#lecture-4-2', go: 'Run the code in 4.2' },
    { k: 'practice', g: 'Practise', col: 'p-rose', name: 'Practice', n: c.practice, unit: 'practice questions', desc: 'Ten in every section, in eleven kinds, with hints and retries, and a mixed review for each part of the course.', href: '#review-2', go: 'Try a mixed review' },
    { k: 'questions', g: 'Practise', col: 'p-purple', name: 'Questions', n: c.polls + c.predict, unit: 'polls and predict-first questions', desc: 'Vote in class, predict before you look, and pin your own question to the paragraph you are stuck on.', href: '#lecture-4-2', go: 'See a class poll' }
  ];
  const YOU = c => ({ k: 'you', g: 'You', col: 'maroon-ink', soft: 'maroon-soft', name: 'You', n: c.chapters, unit: 'chapters, at your own pace', desc: 'Everything leads to you. The site keeps your progress in this browser: sections read, exercises passed, practice finished, your pen notes and edited code. You can switch it off.', href: '#lecture-1', go: 'Start with Chapter 1' });
  const DEFAULT = { sections: 103, slides: 2468, examples: 111, simulations: 171, animations: 70, interactives: 247, cells: 255, listings: 76, exercises: 116, practice: 1030, polls: 112, predict: 116, figures: 766, playgrounds: 25, playgrounds_open: 17, concepts: 318, paths: 12, chapters: 13 };
  const colorVars = f => `--c:var(--${f.col});--cs:var(--${f.soft || f.col + '-soft'})`;
  const icon = k => `<svg class="hi-ic" viewBox="0 0 24 24" aria-hidden="true">${ICON[k]}</svg>`;
  const reduced = () => window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches;

  /* ---------- a player that runs one scene in one <svg> ---------- */
  function Player(svg, { dur = 4300, onEnd } = {}) {
    let scene = null, start = 0, raf = 0, paused = true, elapsed = 0;
    const frame = now => {
      raf = 0; if (paused || !scene) return;
      const t = Math.min(1, (now - start) / dur);
      svg.innerHTML = SC[scene](t);
      if (t < 1) raf = requestAnimationFrame(frame);
      else { elapsed = dur; if (onEnd) onEnd(); }
    };
    return {
      play(k) { scene = k; elapsed = 0; if (reduced()) { svg.innerHTML = SC[k](1); if (onEnd) setTimeout(onEnd, 0); return; } paused = false; start = performance.now(); if (!raf) raf = requestAnimationFrame(frame); },
      show(k, t = 1) { scene = k; svg.innerHTML = SC[k](t); },
      pause() { if (paused) return; paused = true; elapsed = performance.now() - start; if (raf) cancelAnimationFrame(raf); raf = 0; },
      resume() { if (!paused || !scene || elapsed >= dur) return; paused = false; start = performance.now() - elapsed; if (!raf) raf = requestAnimationFrame(frame); },
      get done() { return elapsed >= dur; }
    };
  }
  const onSeen = (el, cb, th = 0.35) => { const io = new IntersectionObserver(es => es.forEach(e => cb(e.isIntersecting)), { threshold: th }); io.observe(el); return io; };

  /* ---------- a tour: the neurons are the buttons, one stage plays the scene ---------- */
  function tour(box, feats, buttons, svg, cap, playBtn, opts = {}) {
    let i = 0, touring = opts.auto !== false && !reduced(), hold = 0, visible = false;
    const setCap = f => {
      cap.style.cssText = colorVars(f);
      cap.querySelector('.hi-n').textContent = fmt(f.n);
      cap.querySelector('.hi-u').textContent = f.unit;
      cap.querySelector('.hi-d').textContent = f.desc;
      const a = cap.querySelector('.hi-go'); a.href = f.href; a.textContent = f.go + ' →';
      svg.setAttribute('aria-label', `${f.name}: ${f.desc}`);
    };
    const select = (j, from) => {
      i = j; const f = feats[i];
      buttons.forEach((b, k) => { b.setAttribute('aria-pressed', k === i ? 'true' : 'false'); b.classList.toggle('on', k === i); });
      box.style.cssText = colorVars(f);
      setCap(f);
      if (opts.onSel) opts.onSel(i, from);
      if (visible || from === 'user') P1.play(f.k); else P1.show(f.k, 1);
    };
    const next = () => { clearTimeout(hold); if (touring && visible) hold = setTimeout(() => select((i + 1) % feats.length), 1500); };
    const P1 = Player(svg, { onEnd: next });
    const setTour = on => { touring = on && !reduced(); playBtn.setAttribute('aria-pressed', touring ? 'true' : 'false'); playBtn.title = playBtn.ariaLabel = touring ? 'Pause the tour' : 'Play the tour'; if (!touring) clearTimeout(hold); };
    buttons.forEach((b, k) => b.addEventListener('click', () => { setTour(false); select(k, 'user'); }));
    playBtn.addEventListener('click', () => { const on = !touring; setTour(on); if (on) select((i + 1) % feats.length, 'user'); });
    cap.querySelector('.hi-rep').addEventListener('click', () => P1.play(feats[i].k));
    setTour(touring); select(0);
    onSeen(box, v => { visible = v; if (v) { if (P1.done) next(); else if (touring) P1.resume(); } else { P1.pause(); clearTimeout(hold); } });
    if (!touring) P1.show(feats[0].k, 1);
    return { select, setTour };
  }
  const capHTML = () => `<figcaption class="hi-cap"><div class="hi-num"><b class="hi-n"></b><span class="hi-u"></span></div><p class="hi-d"></p><div class="hi-acts"><a class="btn primary hi-go" href="#"></a><button type="button" class="hi-btn hi-rep" title="Replay" aria-label="Replay"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 12a8 8 0 1 0 2.4-5.7"/><path d="M4 4v4h4"/></svg></button><button type="button" class="hi-btn hi-tour" aria-pressed="true"><svg class="i-pause" viewBox="0 0 24 24" aria-hidden="true"><path d="M8 5v14M16 5v14"/></svg><svg class="i-play" viewBox="0 0 24 24" aria-hidden="true"><path d="M7 5l12 7-12 7z"/></svg></button></div></figcaption>`;

  /* ---------- helpers ---------- */
  /* layout by the width of the section: 'side' (network beside the stage), 'wide' (network above it), 'nar' (phones) */
  const modeWatch = build => { let mode = null; const run = () => { const w = host.clientWidth, m = w < 640 ? 'nar' : w < 860 ? 'wide' : 'side'; if (m !== mode) { mode = m; build(m); } }; run(); new ResizeObserver(run).observe(host); };
  const loopWhileSeen = (el, step) => { let raf = 0, on = false; const tick = now => { raf = 0; if (!el.isConnected) return; step(now); if (on) raf = requestAnimationFrame(tick); }; onSeen(el, v => { on = v && !reduced(); if (on && !raf) raf = requestAnimationFrame(tick); }, 0.05); };
  const pct = (v, of) => f1((v / of) * 100) + '%';
  const stageHTML = () => `<figure class="hi-stage"><div class="hi-screen"><svg class="hi-svg" viewBox="0 0 480 300" role="img"></svg></div>${capHTML()}</figure>`;

  /* ---------- the course as a neural network: a forward pass, a backward pass, and the weights change each loop ---------- */
  function network(feats, youF) {
    const LAY = ['Read', 'Explore', 'Practise'], seen = new Set();
    modeWatch(mode => {
      const nar = mode === 'nar', side = mode === 'side';
      const W = nar ? 400 : side ? 600 : 1000, H = nar ? 790 : side ? 430 : 610, CX = side ? [22, 180, 350] : [60, 375, 690];
      const cols = LAY.map(g => feats.map((f, i) => i).filter(i => feats[i].g === g));
      const pos = [];
      cols.forEach((ids, l) => ids.forEach((i, k) => (pos[i] = nar ? [(W * (k + 0.5)) / ids.length, [90, 300, 580][l] + (l === 1 && k % 2 ? 90 : 0)] : [CX[l], (side ? 45 : 60) + ((k + 0.5) * (H - (side ? 55 : 80))) / ids.length])));
      const you = nar ? [W / 2, 730] : side ? [545, H / 2 + 12] : [930, H / 2 + 10];
      const P2 = i => (i < 0 ? you : pos[i]);
      const rnd = mulberry(5), E = [];
      cols.forEach((ids, l) => ids.forEach(a => (l < 2 ? cols[l + 1] : [-1]).forEach(b => E.push({ a, b, l, w: rnd() * 2 - 1 }))));
      const labXY = l => (nar ? [10, [90, 300, 580][l] - 62] : side ? [CX[l] - 20, 4] : [CX[l] - 26, 14]);
      const LABS = ['Input · Read', 'Hidden · Explore', 'Output · Practise', ''];
      const node = (f, i) => `<button type="button" class="hi-nd" data-i="${i}" style="left:${pct(pos[i][0], W)};top:${pct(pos[i][1], H)};${colorVars(f)}" aria-pressed="false"><span class="hi-ndc">${icon(f.k)}</span><span class="hi-ndl"><b>${f.name}</b><i>${fmt(f.n)}</i></span></button>`;
      host.innerHTML = `<div class="hi hi-dn ${mode}"><div class="hi-nwrap"><div class="hi-phase" aria-live="off"></div><div class="hi-net" style="aspect-ratio:${W}/${H}"><svg class="hi-nsvg" viewBox="0 0 ${W} ${H}" aria-hidden="true">${E.map(e => { const p = P2(e.a), q = P2(e.b); return `<line class="hi-e" data-a="${e.a}" data-b="${e.b}" x1="${f1(p[0])}" y1="${f1(p[1])}" x2="${f1(q[0])}" y2="${f1(q[1])}" style="stroke-width:${(0.7 + 2 * Math.abs(e.w)).toFixed(2)}px"/>`; }).join('')}${E.map(e => `<circle class="hi-pu" r="${nar ? 6 : 5.5}" opacity="0" style="fill:var(--${feats[e.a].col})"/>`).join('')}</svg>${LABS.map((t, l) => { const [x, y] = labXY(l); return !t ? '' : `<span class="hi-lay" style="left:${pct(x, W)};top:${pct(y, H)}">${t}</span>`; }).join('')}${feats.map(node).join('')}<button type="button" class="hi-you" aria-pressed="false" aria-label="You: your progress" style="left:${pct(you[0], W)};top:${pct(you[1], H)}"><span class="hi-yo"><svg viewBox="0 0 44 44" aria-hidden="true"><circle cx="22" cy="22" r="19" class="hi-yb"/><circle cx="22" cy="22" r="19" class="hi-yr" stroke-dasharray="119.4" stroke-dashoffset="119.4" transform="rotate(-90 22 22)"/></svg><b>You</b></span><i class="hi-yc"></i></button></div></div>${stageHTML()}</div>`;
      const box = host.querySelector('.hi-dn'), lines = [...box.querySelectorAll('.hi-e')], pus = [...box.querySelectorAll('.hi-pu')], nodes = [...box.querySelectorAll('.hi-nd')], youEl = box.querySelector('.hi-you'), phase = box.querySelector('.hi-phase');
      const setYou = () => { box.querySelector('.hi-yr').setAttribute('stroke-dashoffset', f1(119.4 * (1 - seen.size / feats.length))); box.querySelector('.hi-yc').textContent = `${seen.size} of ${feats.length} seen`; };
      setYou();
      tour(box, [...feats, youF], [...nodes, youEl], box.querySelector('.hi-svg'), box.querySelector('.hi-cap'), box.querySelector('.hi-tour'), { onSel: i => { const y = i === feats.length; lines.forEach(l => l.classList.toggle('on', y ? +l.dataset.b === -1 : +l.dataset.a === i || +l.dataset.b === i)); if (!y) seen.add(i); setYou(); } });
      const layerOf = i => LAY.indexOf(feats[i].g), glow = (el, d) => el.style.setProperty('--g', Math.max(0, 1 - Math.abs(d) * 2.5).toFixed(2));
      const fwd = u => { E.forEach((e, j) => { const k = u - e.l, cc = pus[j]; if (k > 0 && k < 1) { const p = P2(e.a), q = P2(e.b), s2 = ez(k); cc.setAttribute('cx', f1(p[0] + (q[0] - p[0]) * s2)); cc.setAttribute('cy', f1(p[1] + (q[1] - p[1]) * s2)); cc.setAttribute('opacity', (0.3 + 0.7 * Math.abs(e.w)).toFixed(2)); cc.style.fill = `var(--${feats[e.a].col})`; } else cc.setAttribute('opacity', '0'); }); nodes.forEach((n, i) => glow(n, u - layerOf(i))); glow(youEl, u - 3); };
      const back = u => { E.forEach((e, j) => { const k = u - (2 - e.l), cc = pus[j]; if (k > 0 && k < 1 && Math.abs(e.w) > 0.25) { const p = P2(e.b), q = P2(e.a), s2 = ez(k); cc.setAttribute('cx', f1(p[0] + (q[0] - p[0]) * s2)); cc.setAttribute('cy', f1(p[1] + (q[1] - p[1]) * s2)); cc.setAttribute('opacity', (0.35 + 0.65 * Math.abs(e.w)).toFixed(2)); cc.style.fill = 'var(--p-rose)'; } else cc.setAttribute('opacity', '0'); }); nodes.forEach((n, i) => glow(n, u - (3 - layerOf(i)))); glow(youEl, u); };
      const PER = 6400, PH = ['Forward pass: you read, explore and practise', 'Backward pass: feedback shows what to review', 'Weights updated: on to the next topic'];
      let cyc = -1, lastPh = -1;
      const setPh = k => { if (k === lastPh) return; lastPh = k; phase.textContent = PH[k]; phase.classList.toggle('bk', k === 1); };
      if (reduced()) setPh(0);
      loopWhileSeen(box, now => {
        const T = now % PER, u = T / PER, cy = Math.floor(now / PER);
        if (cy !== cyc) { if (cyc >= 0) { E.forEach(e => (e.w = Math.max(-1, Math.min(1, e.w + (rnd() - 0.5) * 0.6)))); lines.forEach((l, j) => (l.style.strokeWidth = (0.7 + 2 * Math.abs(E[j].w)).toFixed(2) + 'px')); } cyc = cy; }
        if (u < 0.48) { setPh(0); fwd((u / 0.48) * 3.4); } else if (u < 0.86) { setPh(1); back(((u - 0.48) / 0.38) * 3.3); } else { setPh(2); fwd(-1); }
      });
    });
  }

  /* ---------- styles (one block, .hi- prefix) ---------- */
  const css = `
.hi { --c: var(--p-blue); --cs: var(--p-blue-soft); margin: 0 0 8px; }
.hi-svg { display: block; width: 100%; height: auto; }
.hi-svg text { font-family: var(--ui); }
.hi-pg { fill: var(--surface); stroke: var(--line); stroke-width: 1.2px; }
.hi-sk { fill: var(--sunk); } .hi-soft { fill: var(--cs); } .hi-bar { fill: var(--line); } .hi-mar { fill: var(--maroon); }
.hi-cf { fill: var(--c); } .hi-gd { fill: var(--good); } .hi-dim { fill: var(--line); } .hi-dot { fill: var(--sunk); stroke: var(--line); }
.hi-cs { fill: none; stroke: var(--c); stroke-width: 2.4px; stroke-linecap: round; stroke-linejoin: round; }
.hi-step { fill: none; stroke: var(--c); stroke-width: 1.6px; stroke-dasharray: 4 3; }
.hi-ax { stroke: var(--line); stroke-width: 1.4px; }
.hi-out { fill: var(--surface); stroke: var(--line); stroke-width: 1.4px; }
.hi-ans { fill: color-mix(in srgb, var(--good) 14%, var(--surface)); stroke: var(--good); stroke-width: 1.4px; }
.hi-on { stroke: var(--c); stroke-width: 2px; }
.hi-slide { stroke: var(--c); stroke-width: 1.6px; }
.hi-card { filter: drop-shadow(0 2px 4px rgba(0,0,0,.08)); }
.hi-rule { stroke: var(--maroon-ink); stroke-width: 1.4px; }
.hi-pen { fill: none; stroke: var(--p-rose); stroke-width: 3px; stroke-linecap: round; }
.hi-tip { fill: var(--ink); } .hi-tipt { fill: var(--surface); font: 600 11px var(--ui); }
.hi-cur { fill: var(--surface); stroke: var(--ink); stroke-width: 1.3px; stroke-linejoin: round; }
.hi-ring { fill: var(--c); opacity: .25; }
.hi-caret { fill: var(--ink); }
.hi-t { font: 500 12.5px var(--ui); fill: var(--ink); }
.hi-ts { font: 500 10.5px var(--ui); fill: var(--ink-2); }
.hi-tiny { font: 700 9.5px var(--ui); }
.hi-tab { font: 700 6.5px var(--ui); letter-spacing: .08em; fill: var(--surface); }
.hi-tw { font: 500 11.5px var(--ui); fill: var(--surface); }
.hi-onm { font: 500 11.5px var(--ui); fill: var(--on-maroon, #fff); } .hi-onmf { fill: var(--on-maroon, #fff); }
.hi-th { font: 600 17px var(--head); fill: var(--maroon-ink); letter-spacing: .03em; font-variant: small-caps; }
.hi-th.hi-sm { font-size: 13px; }
.hi-tm { font: 500 12px var(--mono); fill: var(--ink); white-space: pre; }
.hi-cm { fill: var(--ink-2); }
.hi-ser { font: italic 17px "Source Serif 4", Georgia, serif; fill: var(--ink); }
.hi-tc { fill: var(--c); } .hi-good { fill: var(--good); }
.hi-b { font-weight: 700; } .hi-big { font-size: 15px; } .hi-huge { font-size: 26px; font-weight: 700; }
.hi-mid { text-anchor: middle; } .hi-end { text-anchor: end; }
.hi-ic { width: 1.25em; height: 1.25em; fill: none; stroke: currentColor; stroke-width: 1.9; stroke-linecap: round; stroke-linejoin: round; flex: none; }
.hi-screen { background: var(--cs); border: 2px solid var(--c); border-radius: 12px; padding: .5em; transition: background .3s, border-color .3s; }
.hi-cap { display: grid; grid-template-columns: auto minmax(0, 1fr); grid-template-rows: auto auto; gap: .2em 1em; align-items: center; padding: .8em .2em 0; min-height: 6.4em; }
.hi-num { grid-row: 1 / 3; display: flex; flex-direction: column; align-items: flex-start; min-width: 6.5em; }
.hi-num b { font: 700 2.3em/1 var(--head); color: var(--c); }
.hi-num span { font: 600 .78em var(--ui); color: var(--ink-2); max-width: 11em; line-height: 1.25; margin-top: .25em; }
.hi-d { margin: 0; font: 400 .95em/1.45 var(--ui); color: var(--ink); min-height: 2.9em; }
.hi-acts { display: flex; gap: .5em; align-items: center; flex-wrap: wrap; }
.hi-acts .btn { padding: .35em .9em; font-size: .88em; }
.hi-btn { width: 2.1em; height: 2.1em; display: grid; place-items: center; border-radius: 50%; border: 1px solid var(--line); background: var(--surface); color: var(--ink); cursor: pointer; padding: 0; }
.hi-btn:hover { border-color: var(--c); color: var(--c); }
.hi-btn svg { width: 1em; height: 1em; fill: none; stroke: currentColor; stroke-width: 2.2; stroke-linecap: round; stroke-linejoin: round; }
.hi-tour .i-play, .hi-tour[aria-pressed="true"] .i-pause { display: block; } .hi-tour .i-pause, .hi-tour[aria-pressed="true"] .i-play { display: none; }
.hi-tour .i-play path { fill: currentColor; }
.hi-stage { margin: 0; min-width: 0; }
@media (max-width: 520px) { .hi-cap { grid-template-columns: minmax(0, 1fr); } .hi-d { min-height: 5.8em; } .hi-num { grid-row: auto; flex-direction: row; align-items: baseline; gap: .5em; } .hi-num span { max-width: none; } }
/* D network */
.hi-dn { display: grid; align-items: center; }
.hi-net { position: relative; width: 100%; }
.hi-nsvg { position: absolute; inset: 0; width: 100%; height: 100%; }
.hi-e { stroke: color-mix(in srgb, var(--ink-2) 42%, var(--line)); opacity: .9; transition: stroke .3s; }
.hi-e.on { stroke: var(--c); opacity: 1; }
.hi-lay { position: absolute; font: 600 .82em var(--head); letter-spacing: .12em; text-transform: uppercase; color: var(--ink-2); white-space: nowrap; }
.hi-nd { position: absolute; transform: translate(-1.6em, -50%); display: flex; align-items: center; gap: .55em; padding: 0; border: 0; background: none; color: var(--ink); cursor: pointer; font: 700 1.02em var(--ui); text-align: left; z-index: 1; }
.hi-ndc { width: 3.2em; height: 3.2em; flex: none; display: grid; place-items: center; border-radius: 50%; background: var(--surface); border: 2px solid var(--c); color: var(--c); box-shadow: 0 0 0 calc(var(--g, 0) * 8px) var(--cs); transition: background .2s, color .2s; }
.hi-ndl { display: flex; flex-direction: column; line-height: 1.15; background: var(--bg); padding: .1em .35em; border-radius: 5px; }
.hi-ndl i { font: 700 1.05em var(--head); font-style: normal; color: var(--c); }
.hi-nd.on .hi-ndc, .hi-nd:hover .hi-ndc { background: var(--c); color: var(--surface); }
.hi-you { position: absolute; transform: translate(-50%, -1.45em); padding: 0; border: 0; background: none; cursor: pointer; z-index: 1; display: flex; flex-direction: column; align-items: center; gap: .15em; font: 600 .95em var(--ui); color: var(--ink-2); --c: var(--maroon-ink); }
.hi-yo { position: relative; width: 3.6em; height: 3.6em; display: grid; place-items: center; border-radius: 50%; box-shadow: 0 0 0 calc(var(--g, 0) * 9px) var(--maroon-soft); }
.hi-yo svg { position: absolute; inset: 0; width: 100%; height: 100%; }
.hi-yo b { position: relative; font: 700 .95em var(--head); color: var(--maroon-ink); letter-spacing: .04em; }
.hi-yb { fill: var(--surface); stroke: var(--line); stroke-width: 3; }
.hi-yr { fill: none; stroke: var(--maroon-ink); stroke-width: 3.5; stroke-linecap: round; transition: stroke-dashoffset .6s; }
.hi-you.on .hi-yb, .hi-you:hover .hi-yb { fill: var(--maroon-soft); }
.hi-yc { font-style: normal; white-space: nowrap; background: var(--bg); padding: 0 .3em; border-radius: 4px; }
.hi-dn.nar { grid-template-columns: minmax(0, 1fr); }
.hi-dn.nar .hi-nd { flex-direction: column; transform: translate(-50%, -1.6em); gap: .15em; text-align: center; font-size: .74em; }
.hi-dn.nar .hi-ndl { align-items: center; }
.hi-dn.side { grid-template-columns: minmax(0, 1.45fr) minmax(0, 1fr); gap: 1.6em; }
.hi-dn.side .hi-nwrap { font-size: clamp(12px, 1.55cqi, 15px); }
.hi-dn.side .hi-nd { transform: translate(-1.35em, -50%); gap: .45em; font-size: .92em; }
.hi-dn.side .hi-ndc { width: 2.7em; height: 2.7em; }
.hi-dn.side .hi-lay { font-size: .72em; }
.hi-dn.side .hi-phase { font-size: .85em; }
.hi-dn.side .hi-stage { grid-template-columns: minmax(0, 1fr); gap: .6em; align-self: start; margin-top: 4em; }
.hi-host { container-type: inline-size; }
.hi-dn { grid-template-columns: minmax(0, 1fr); gap: .6em; }
.hi-nwrap { min-width: 0; max-width: 64em; width: 100%; margin: 0 auto; }
.hi-phase { text-align: center; font: 600 .95em var(--mono); color: var(--ink-2); min-height: 1.6em; margin-bottom: .6em; }
.hi-phase.bk { color: var(--p-rose); }
.hi-dn .hi-stage { display: grid; grid-template-columns: minmax(0, 1.25fr) minmax(0, 1fr); gap: 1.4em; align-items: center; max-width: 60em; width: 100%; margin: 0 auto; }
.hi-dn .hi-cap { grid-template-columns: minmax(0, 1fr); padding-top: 0; }
.hi-dn .hi-num { grid-row: auto; flex-direction: row; align-items: baseline; gap: .5em; }
.hi-dn .hi-num span { max-width: none; }
@container (max-width: 620px) { .hi-dn .hi-stage { grid-template-columns: minmax(0, 1fr); } }
`;
  const st = document.createElement('style'); st.textContent = css; document.head.appendChild(st);

  /* ---------- mount ---------- */
  const go = c0 => {
    const c = Object.assign({}, DEFAULT, c0);
    root.innerHTML = '<div class="hi-host"></div>';
    host = root.querySelector('.hi-host');
    network(FEATS(c), YOU(c));
  };
  fetch('data/inside.json', { cache: 'no-cache' }).then(r => (r.ok ? r.json() : {})).catch(() => ({})).then(go);
})();
