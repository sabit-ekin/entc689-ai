/* Playgrounds catalog: every lab on the Playgrounds tab (#playgrounds), in gallery order.
   slug     the lab's address (#play-slug) and its files js/play/<slug>-algo.js (pure algorithms, tested in node by
            tools/check_playgrounds.py) and js/play/<slug>.js (the page)
   ready    false shows the card as "coming soon"
   topic    one of TOPICS (the gallery filter)
   methods  what the lab covers (chips on the card, and the search index)
   notes    sections of the course notes that teach these methods (pids like '4.5')
   uses     shared extras loaded before the lab (js/play/<use>-algo.js and <use>.js), e.g. 'data' for Your data
   scripts  other files loaded first, e.g. a section's widget file whose math the lab reuses (pinn: js/widgets-ch09b.js)
   tagline  the one line under the card title (blurb is the lab page's intro and is searched)
   thumb    the card image: an inline SVG (viewBox 0 0 160 96) drawn with the palette tokens, from TH below */
(function () {
  const v = n => `var(--p-${n})`, s = n => `var(--p-${n}-soft)`;
  const svg = b => `<svg viewBox="0 0 160 96" aria-hidden="true">${b}</svg>`;

  /* ---- card images (style B, Dec 2026): each fills its frame and shows the method at work.
     Hover animation (CSS in index.html): paths with class "an" and pathLength="1" draw in, marks with class "pop" (and --i
     for the delay) pop in. Use "an" only on solid <path> strokes (a dash pattern would be lost while it draws). */
  const R = i => { const x = Math.sin(i * 12.9898 + 78.233) * 43758.5453; return x - Math.floor(x); };
  const HALO = 'var(--surface)';
  const f1 = n => +n.toFixed(1);
  const dot = (x, y, r, c, i) => `<circle class="pop" style="--i:${i}" cx="${f1(x)}" cy="${f1(y)}" r="${r}" fill="${v(c)}" stroke="${HALO}" stroke-width="1.2"/>`;
  const box = (x, y, r, c, i) => `<rect class="pop" style="--i:${i}" x="${f1(x - r)}" y="${f1(y - r)}" width="${2 * r}" height="${2 * r}" rx="1" fill="${v(c)}" stroke="${HALO}" stroke-width="1.2"/>`;
  const tx = (x, y, t, size, fill, extra) => `<text x="${f1(x)}" y="${f1(y)}" font-size="${size}" fill="${fill}" font-family="Open Sans, Arial, sans-serif"${extra ? ' ' + extra : ''}>${t}</text>`;
  const pd = p => 'M' + p.map(q => f1(q[0]) + ' ' + f1(q[1])).join('L');
  const draw = (d, c, w, extra) => `<path class="an" pathLength="1" d="${d}" fill="none" stroke="${v(c)}" stroke-width="${w}" stroke-linejoin="round" stroke-linecap="round"${extra ? ' ' + extra : ''}/>`;
  const gauss = (mu, sg, amp, base) => { const p = []; for (let x = 6; x <= 154; x += 2) p.push([x, base - amp * Math.exp(-0.5 * ((x - mu) / sg) ** 2)]); return p; };
  const grid = `<g opacity=".5">${Array.from({ length: 9 }, (_, i) => `<line x1="${16 * (i + 1)}" y1="0" x2="${16 * (i + 1)}" y2="96" stroke="var(--surface)" stroke-width=".6"/>`).join('')}</g>`;
  const B = (bg, body) => svg(`<rect width="160" height="96" fill="${s(bg)}"/>` + grid + body);

  const TH = {
    classify: () => {
      let o = `<path d="M0 0H88C70 30 96 62 76 96H0Z" fill="${s('orange')}"/>`;
      o += `<path d="M88 0C70 30 96 62 76 96" fill="none" stroke="${v('slate')}" stroke-width="12" stroke-opacity=".1"/>`;
      o += `<path d="M74 0C56 30 82 62 62 96" fill="none" stroke="${v('orange')}" stroke-opacity=".55" stroke-dasharray="3 3"/><path d="M102 0C84 30 110 62 90 96" fill="none" stroke="${v('blue')}" stroke-opacity=".55" stroke-dasharray="3 3"/>`;
      o += draw('M88 0C70 30 96 62 76 96', 'slate', 2);
      [[20, 18], [38, 40], [16, 58], [50, 72], [30, 84], [54, 22], [62, 50], [12, 36], [42, 60]].forEach(([x, y], i) => (o += dot(x, y, 3.8, 'orange', i)));
      [[112, 16], [130, 38], [104, 56], [140, 70], [118, 84], [146, 22], [96, 34], [124, 60], [150, 50]].forEach(([x, y], i) => (o += box(x, y, 3.4, 'blue', i + 9)));
      o += `<circle cx="66" cy="30" r="8" fill="none" stroke="${v('purple')}" stroke-width="1.8"/><circle cx="66" cy="30" r="2" fill="${v('purple')}"/>`;
      o += `<rect class="pop" style="--i:18" x="74" y="8" width="30" height="13" rx="6.5" fill="${s('purple')}" stroke="${v('purple')}"/>` + tx(89, 17.4, '0.82', 7.5, v('purple'), 'text-anchor="middle" font-weight="700"');
      return B('blue', o);
    },
    optimize: () => {
      let o = '';
      [50, 40, 31, 23, 15, 8].forEach(r => (o += `<ellipse cx="110" cy="56" rx="${r * 1.6}" ry="${r}" fill="${v('teal')}" fill-opacity=".1" stroke="${v('teal')}" stroke-opacity=".45"/>`));
      const gd = [[14, 12], [36, 48], [48, 20], [64, 54], [74, 36], [86, 60], [96, 50], [110, 56]];
      o += draw(pd(gd), 'orange', 2);
      gd.slice(1, -1).forEach(([x, y], i) => (o += `<circle class="pop" style="--i:${i + 4}" cx="${x}" cy="${y}" r="2.2" fill="${v('orange')}"/>`));
      o += draw('M14 12C40 18 58 74 92 64S106 54 110 56', 'purple', 2.2);
      o += draw(pd([[14, 12], [44, 26], [72, 40], [96, 51], [110, 56]]), 'blue', 2.2);
      o += `<circle cx="14" cy="12" r="4" fill="${v('slate')}" stroke="${HALO}" stroke-width="1.2"/>`;
      o += `<path class="pop" style="--i:12" d="M110 49l2 4.6 5 .4-3.8 3.3 1.2 4.9-4.4-2.6-4.4 2.6 1.2-4.9-3.8-3.3 5-.4z" fill="${v('gold')}" stroke="${HALO}" stroke-width=".8"/>`;
      [['GD', 'orange'], ['momentum', 'purple'], ['Adam', 'blue']].forEach(([t, c], i) => (o += `<rect x="112" y="${8 + i * 10}" width="7" height="2.4" fill="${v(c)}"/>` + tx(121, 11 + i * 10, t, 6.2, v(c), 'font-weight="700"')));
      return B('teal', o);
    },
    neural: () => {
      const L = [[22, [24, 48, 72]], [62, [14, 36, 58, 80]], [102, [14, 36, 58, 80]], [140, [36, 60]]];
      let o = '', k = 0;
      for (let i = 0; i < 3; i++) for (const a of L[i][1]) for (const b of L[i + 1][1]) {
        const w = R(++k) * 2 - 1;
        o += `<line x1="${L[i][0]}" y1="${a}" x2="${L[i + 1][0]}" y2="${b}" stroke="${v(w > 0 ? 'blue' : 'rose')}" stroke-opacity="${(0.3 + 0.6 * Math.abs(w)).toFixed(2)}" stroke-width="${(0.5 + 2.4 * Math.abs(w)).toFixed(2)}"/>`;
      }
      o += draw('M62 36L102 58', 'gold', 3.4);
      k = 0;
      L.forEach(([x, ys], i) => ys.forEach(y => {
        const a = 0.3 + 0.7 * R(100 + k), c = ['blue', 'purple', 'purple', 'orange'][i];
        o += `<g class="pop" style="--i:${k++}"><circle cx="${x}" cy="${y}" r="7.5" fill="${s(c)}" stroke="${v(c)}" stroke-width="1.6"/><circle cx="${x}" cy="${y}" r="${(2 + 4 * a).toFixed(1)}" fill="${v(c)}"/></g>`;
      }));
      return B('purple', o);
    },
    cluster: () => {
      const C = [[42, 34, 'blue'], [118, 30, 'rose'], [86, 72, 'green']];
      let o = `<path d="M80 0L76 52L0 92M76 52L160 70" fill="none" stroke="${v('slate')}" stroke-opacity=".35" stroke-dasharray="3 3"/>`;
      C.forEach(([x, y, c]) => (o += `<ellipse cx="${x}" cy="${y}" rx="30" ry="20" fill="${v(c)}" fill-opacity=".1" stroke="${v(c)}" stroke-opacity=".5"/><ellipse cx="${x}" cy="${y}" rx="17" ry="11" fill="${v(c)}" fill-opacity=".14" stroke="${v(c)}" stroke-opacity=".6"/>`));
      let k = 0;
      C.forEach(([cx, cy, c], j) => { for (let i = 0; i < 9; i++) { const a = R(j * 50 + i) * 6.283, r = 4 + 16 * R(j * 50 + i + 20); o += dot(cx + r * Math.cos(a) * 1.3, cy + r * Math.sin(a) * 0.8, 2.8, c, k++); } });
      C.forEach(([x, y]) => (o += `<g class="pop" style="--i:${k++}"><path d="M${x - 5} ${y - 5}l10 10m0-10l-10 10" stroke="${HALO}" stroke-width="5" stroke-linecap="round"/><path d="M${x - 5} ${y - 5}l10 10m0-10l-10 10" stroke="var(--ink)" stroke-width="2.4" stroke-linecap="round"/></g>`));
      return B('gold', o);
    },
    dimred: () => {
      // a Swiss roll seen end-on (a spiral), unrolled into a strip; colors follow the position along the roll
      const C = ['blue', 'teal', 'green', 'gold', 'orange', 'rose'], N = 36;
      const col = i => C[Math.min(5, Math.floor(i / N * 6))];
      const sp = []; for (let i = 0; i <= 80; i++) { const t = 1.5 * Math.PI + i / 80 * 3 * Math.PI; sp.push([40 + 2.2 * t * Math.cos(t), 48 + 2.2 * t * Math.sin(t)]); }
      let o = `<path d="${pd(sp)}" fill="none" stroke="${v('slate')}" stroke-opacity=".25" stroke-width="9" stroke-linecap="round"/>`;
      for (let i = 0; i < N; i++) { const t = 1.5 * Math.PI + (i + 0.5) / N * 3 * Math.PI, j = (R(i) - 0.5) * 4; o += dot(40 + (2.2 * t + j) * Math.cos(t), 48 + (2.2 * t + j) * Math.sin(t), 2.4, col(i), i); }
      o += draw('M76 48H90', 'slate', 2) + `<path d="M86 43l5 5-5 5" fill="none" stroke="${v('slate')}" stroke-width="2"/>`;
      o += `<rect x="98" y="28" width="56" height="40" rx="3" fill="var(--surface)" fill-opacity=".5" stroke="${v('slate')}" stroke-opacity=".4"/>`;
      for (let i = 0; i < N; i++) o += dot(102 + (i / (N - 1)) * 48, 34 + (i % 3) * 14 + (R(i + 9) - 0.5) * 6, 2.4, col(i), N + i);
      o += tx(40, 92, '3-D roll', 6.5, 'var(--ink)', 'text-anchor="middle" font-weight="700"') + tx(126, 80, '2-D map', 6.5, 'var(--ink)', 'text-anchor="middle" font-weight="700"');
      return B('green', o);
    },
    rl: () => {
      // a real value iteration on a 7 x 4 grid: goal +1, trap -1, two walls, gamma 0.9; arrows follow the greedy policy
      const W = 7, H = 4, G = [6, 0], T = [6, 1], wall = (i, j) => i === 3 && (j === 1 || j === 2);
      const term = (i, j) => (i === G[0] && j === G[1]) || (i === T[0] && j === T[1]);
      let V = Array.from({ length: W }, () => Array(H).fill(0));
      const M = [[1, 0], [0, -1], [-1, 0], [0, 1]];
      const nb = (i, j, m) => { const a = i + m[0], b = j + m[1]; return a < 0 || b < 0 || a >= W || b >= H || wall(a, b) ? [i, j] : [a, b]; };
      const val = (i, j) => (i === G[0] && j === G[1] ? 1 : i === T[0] && j === T[1] ? -1 : V[i][j]);
      for (let it = 0; it < 40; it++) V = V.map((c, i) => c.map((_, j) => (term(i, j) || wall(i, j) ? 0 : Math.max(...M.map(m => 0.9 * val(...nb(i, j, m)))))));
      let o = '', k = 0;
      for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) {
        const x = 10 + i * 20, y = 8 + j * 20;
        if (wall(i, j)) { o += `<rect x="${x}" y="${y}" width="19" height="19" fill="${v('slate')}"/>`; continue; }
        if (term(i, j)) { const g = i === G[0] && j === G[1]; o += `<rect class="pop" style="--i:${30}" x="${x}" y="${y}" width="19" height="19" fill="${v(g ? 'gold' : 'rose')}"/>` + tx(x + 9.5, y + 13, g ? '+1' : '−1', 7.5, 'var(--surface)', 'text-anchor="middle" font-weight="700"'); continue; }
        o += `<rect class="pop" style="--i:${k++}" x="${x}" y="${y}" width="19" height="19" fill="${v('teal')}" fill-opacity="${(0.1 + 0.75 * Math.max(0, V[i][j])).toFixed(2)}"/>`;
        let best = 0; M.forEach((m, q) => { if (val(...nb(i, j, m)) > val(...nb(i, j, M[best]))) best = q; });
        const [dx, dy] = M[best], cx = x + 9.5, cy = y + 9.5;
        o += `<path d="M${f1(cx - dx * 5)} ${f1(cy - dy * 5)}L${f1(cx + dx * 5)} ${f1(cy + dy * 5)}m${f1(-dx * 3 - dy * 3)} ${f1(-dy * 3 + dx * 3)}l${f1(dx * 3 + dy * 3)} ${f1(dy * 3 - dx * 3)}l${f1(-dx * 3 + dy * 3)} ${f1(-dy * 3 - dx * 3)}" fill="none" stroke="var(--ink)" stroke-opacity=".7" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"/>`;
      }
      o += `<rect x="9.5" y="67.5" width="20" height="20" fill="none" stroke="${v('orange')}" stroke-width="1.8"/>` + tx(19.5, 94.5, 'V = ' + V[0][3].toFixed(2), 5.6, v('orange'), 'text-anchor="middle" font-weight="700"');
      return B('slate', o);
    },
    search: () => {
      // a real A* search (Manhattan heuristic) on a 10 x 6 grid with two walls: expanded cells, the frontier and the path
      const W = 10, H = 6, S = [0, 5], Gl = [9, 0], wall = (i, j) => (i === 3 && j <= 3) || (i === 6 && j >= 2);
      const h = (i, j) => Math.abs(i - Gl[0]) + Math.abs(j - Gl[1]), key = (i, j) => i + ',' + j;
      const g = { [key(...S)]: 0 }, par = {}, closed = [], open = [S];
      while (open.length) {
        open.sort((a, b) => (g[key(...a)] + h(...a)) - (g[key(...b)] + h(...b)) || h(...a) - h(...b));
        const [i, j] = open.shift(); if (closed.some(c => c[0] === i && c[1] === j)) continue;
        closed.push([i, j]); if (i === Gl[0] && j === Gl[1]) break;
        [[1, 0], [-1, 0], [0, 1], [0, -1]].forEach(([dx, dy]) => { const a = i + dx, b = j + dy, kk = key(a, b); if (a < 0 || b < 0 || a >= W || b >= H || wall(a, b)) return; if (g[kk] === undefined || g[key(i, j)] + 1 < g[kk]) { g[kk] = g[key(i, j)] + 1; par[kk] = [i, j]; open.push([a, b]); } });
      }
      const cx = i => 5 + i * 15 + 7, cy = j => 3 + j * 15 + 7;
      let o = '';
      for (let i = 0; i < W; i++) for (let j = 0; j < H; j++) {
        const x = 5 + i * 15, y = 3 + j * 15;
        if (wall(i, j)) o += `<rect x="${x}" y="${y}" width="14" height="14" fill="${v('slate')}"/>`;
        else o += `<rect x="${x}" y="${y}" width="14" height="14" fill="var(--surface)" fill-opacity=".55"/>`;
      }
      closed.forEach(([i, j], n) => (o += `<rect class="pop" style="--i:${n}" x="${5 + i * 15}" y="${3 + j * 15}" width="14" height="14" fill="${v('orange')}" fill-opacity=".55"/>`));
      open.filter(([i, j]) => !closed.some(c => c[0] === i && c[1] === j)).forEach(([i, j]) => (o += `<rect x="${5.8 + i * 15}" y="${3.8 + j * 15}" width="12.4" height="12.4" fill="${v('gold')}" fill-opacity=".35"/>`));
      const path = []; let c = Gl; while (c) { path.unshift([cx(c[0]), cy(c[1])]); c = par[key(...c)]; }
      o += draw(pd(path), 'purple', 3);
      o += `<circle cx="${cx(S[0])}" cy="${cy(S[1])}" r="5" fill="${v('green')}" stroke="${HALO}" stroke-width="1.2"/><circle cx="${cx(Gl[0])}" cy="${cy(Gl[1])}" r="5" fill="${v('rose')}" stroke="${HALO}" stroke-width="1.2"/>`;
      return B('orange', o);
    },
    generative: () => {
      // noise particles flow to samples on the target (a ring)
      let o = '';
      for (let i = 0; i < 26; i++) o += `<circle cx="${f1(6 + 148 * R(i + 300))}" cy="${f1(4 + 88 * R(i + 400))}" r="1.6" fill="${v('slate')}" fill-opacity=".45"/>`;
      for (let i = 0; i < 40; i++) { const t = i / 40 * 2 * Math.PI, r = 1 + 0.06 * (R(i) - 0.5); o += dot(96 + 46 * r * Math.cos(t), 48 + 32 * r * Math.sin(t), 2.3, 'purple', i); }
      [[10, 22, 1], [24, 90, -1], [154, 8, 1]].forEach(([x0, y0, ang], n) => {
        const a = Math.atan2((y0 - 48) / 32, (x0 - 96) / 46) + ang * 0.15, x1 = 96 + 46 * Math.cos(a), y1 = 48 + 32 * Math.sin(a), p = [];
        for (let k = 0; k <= 10; k++) { const u = k / 10, jit = (1 - u) * 7; p.push([x0 + (x1 - x0) * u + jit * (R(n * 20 + k) - 0.5), y0 + (y1 - y0) * u + jit * (R(n * 20 + k + 50) - 0.5)]); }
        o += draw(pd(p), 'orange', 1.6) + `<circle cx="${x0}" cy="${y0}" r="3" fill="${v('slate')}"/><circle cx="${f1(x1)}" cy="${f1(y1)}" r="3.2" fill="${v('orange')}" stroke="${HALO}" stroke-width="1.2"/>`;
      });
      o += tx(6, 10, 'noise → data', 6.8, v('orange'), 'font-weight="700"');
      return B('rose', o);
    },
    cnn: () => {
      // a real convolution: a vertical-edge kernel slides over a digit 7; the highlighted output cell is the sum in the box
      const img = ['0111110', '0000010', '0000100', '0001000', '0001000', '0010000', '0010000'].map(r => [...r].map(Number));
      const K = [[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]];
      const out = Array.from({ length: 5 }, (_, r) => Array.from({ length: 5 }, (_, c) => K.reduce((s0, kr, a) => s0 + kr.reduce((s1, kv, b) => s1 + kv * img[r + a][c + b], 0), 0)));
      let o = '';
      img.forEach((row, r) => row.forEach((p, c) => (o += `<rect x="${6 + c * 10}" y="${13 + r * 10}" width="9.4" height="9.4" fill="${v('slate')}" fill-opacity="${p ? 0.85 : 0.12}"/>`)));
      K.forEach((row, r) => row.forEach((kv, c) => (o += `<rect x="${84 + c * 9}" y="${34 + r * 9}" width="8.4" height="8.4" fill="${kv > 0 ? v('teal') : kv < 0 ? v('rose') : 'var(--surface)'}" fill-opacity="${kv ? 0.8 : 1}"/>` + tx(88.2 + c * 9, 40.4 + r * 9, kv > 0 ? '1' : kv < 0 ? '−1' : '0', 4.6, kv ? 'var(--surface)' : 'var(--ink)', 'text-anchor="middle" font-weight="700"'))));
      o += tx(97.5, 29, 'kernel', 6, 'var(--ink)', 'text-anchor="middle" font-weight="700"');
      let k = 0;
      out.forEach((row, r) => row.forEach((y, c) => (o += `<rect class="pop" style="--i:${k++}" x="${118 + c * 8}" y="${28 + r * 8}" width="7.4" height="7.4" fill="${v(y >= 0 ? 'teal' : 'rose')}" fill-opacity="${(0.12 + 0.88 * Math.min(1, Math.abs(y) / 3)).toFixed(2)}"/>`)));
      const R0 = 1, C0 = 2;   // output row 1, column 2
      o += `<rect x="${6 + C0 * 10 - 0.8}" y="${13 + R0 * 10 - 0.8}" width="31" height="31" fill="none" stroke="${v('orange')}" stroke-width="2"/>`;
      o += `<rect x="${118 + C0 * 8 - 0.6}" y="${28 + R0 * 8 - 0.6}" width="8.6" height="8.6" fill="none" stroke="${v('orange')}" stroke-width="1.6"/>`;
      o += draw(`M${6 + C0 * 10 + 30} ${13 + R0 * 10}L${118 + C0 * 8} ${28 + R0 * 8}`, 'orange', 1.2) + draw(`M${6 + C0 * 10 + 30} ${13 + R0 * 10 + 30}L${118 + C0 * 8} ${28 + R0 * 8 + 8}`, 'orange', 1.2);
      o += tx(138, 78, 'sum = ' + out[R0][C0], 6, v('orange'), 'text-anchor="middle" font-weight="700"');
      return B('blue', o);
    },
    language: () => {
      const P = [['on', 0.46], ['down', 0.22], ['there', 0.14], ['up', 0.1], ['still', 0.08]];
      let o = '';
      [['the', 'blue'], ['cat', 'teal'], ['sat', 'orange']].forEach(([t, c], i) => (o += `<rect class="pop" style="--i:${i}" x="${10 + i * 34}" y="8" width="30" height="16" rx="4" fill="${v(c)}"/>` + tx(25 + i * 34, 19.6, t, 9, 'var(--surface)', 'text-anchor="middle" font-weight="700"')));
      o += `<rect x="112" y="8" width="38" height="16" rx="4" fill="none" stroke="${v('purple')}" stroke-width="1.6" stroke-dasharray="3 2"/>` + tx(131, 19.6, '?', 9, v('purple'), 'text-anchor="middle" font-weight="700"');
      P.forEach(([t, p], i) => { const y = 33 + i * 12; o += tx(36, y + 6.6, t, 7, 'var(--ink)', 'text-anchor="end"') + `<rect class="pop" style="--i:${i + 3}" x="40" y="${y}" width="${f1(p * 180)}" height="8" rx="1.5" fill="${v(i ? 'slate' : 'purple')}" fill-opacity="${i ? 0.5 : 1}"/>` + tx(44 + p * 180, y + 6.6, p.toFixed(2), 5.6, 'var(--ink)'); });
      o += `<path d="M134 31.5h4v35h-4" fill="none" stroke="${v('orange')}" stroke-width="1.4"/>` + tx(141, 47, 'top-p', 6, v('orange'), 'font-weight="700"') + tx(141, 55, '0.82', 6, v('orange'), 'font-weight="700"');
      return B('purple', o);
    },
    attention: () => {
      const Tk = ['the', 'cat', 'sat', 'on', 'a', 'mat'], x0 = 34, y0 = 22, d = 11;
      let o = '';
      Tk.forEach((t, i) => { o += tx(x0 - 3, y0 + i * d + 7.6, t, 6.5, 'var(--ink)', 'text-anchor="end"'); o += tx(x0 + i * d + 5.5, y0 - 3, t, 5.6, 'var(--ink)', 'text-anchor="middle"'); });
      const Wt = [];
      for (let i = 0; i < 6; i++) { const r = []; let sum = 0; for (let j = 0; j <= i; j++) { const w = j === i - 1 ? 3 : j === i ? 1.2 : 0.3 + R(i * 7 + j); r.push(w); sum += w; } Wt.push(r.map(w => w / sum)); }
      for (let i = 0; i < 6; i++) for (let j = 0; j < 6; j++)
        o += j > i ? `<rect x="${x0 + j * d}" y="${y0 + i * d}" width="${d - 1}" height="${d - 1}" fill="${v('slate')}" fill-opacity=".1"/>`
          : `<rect class="pop" style="--i:${i * 6 + j}" x="${x0 + j * d}" y="${y0 + i * d}" width="${d - 1}" height="${d - 1}" fill="${v('teal')}" fill-opacity="${(0.12 + 0.88 * Math.min(1, Wt[i][j] * 1.6)).toFixed(2)}"/>`;
      o += `<rect x="${x0 - 1}" y="${y0 + 2 * d - 1}" width="${3 * d + 1}" height="${d + 1}" fill="none" stroke="${v('orange')}" stroke-width="1.8"/>`;
      const bx = 112;
      o += `<line x1="${bx - 4}" y1="84" x2="154" y2="84" stroke="${v('slate')}"/>`;
      Wt[2].forEach((w, j) => (o += `<rect class="pop" style="--i:${36 + j}" x="${bx + j * 14}" y="${f1(84 - w * 70)}" width="10" height="${f1(w * 70)}" fill="${v(j === 1 ? 'orange' : 'teal')}"/>` + tx(bx + j * 14 + 5, 91.5, Tk[j], 5.4, 'var(--ink)', 'text-anchor="middle"')));
      o += draw(`M${x0 + 3 * d + 2} ${y0 + 2.5 * d}C96 ${y0 + 2.5 * d} 100 40 ${bx + 4} 40`, 'orange', 1.4);
      o += tx(bx + 20, 14, 'softmax', 6.5, v('orange'), 'text-anchor="middle" font-weight="700"');
      return B('teal', o);
    },
    gpt: () => {
      // prompt tokens join the residual stream, which passes an attention block and an MLP block, then the next-token probabilities
      let o = '';
      [['The', 'blue'], ['sky', 'teal'], ['is', 'gold'], ['so', 'purple']].forEach(([t, c], i) => {
        const y = 14 + i * 18;
        o += `<path d="M34 ${y + 5.5}C40 ${y + 5.5} 38 50 44 50" fill="none" stroke="${v(c)}" stroke-opacity=".6" stroke-width="1.2"/>`;
        o += `<rect class="pop" style="--i:${i}" x="6" y="${y}" width="28" height="11" rx="3" fill="${v(c)}"/>` + tx(20, y + 8.2, t, 6.8, 'var(--surface)', 'text-anchor="middle" font-weight="700"');
      });
      o += draw('M44 50H118', 'purple', 3);
      [[52, 'attention', 'teal'], [84, 'MLP', 'gold']].forEach(([x, t, c], i) => {
        o += `<path d="M${x + 4} 50V34M${x + 24} 34V50" fill="none" stroke="${v(c)}" stroke-width="1.4"/>`;
        o += `<rect class="pop" style="--i:${4 + i}" x="${x - 2}" y="18" width="32" height="16" rx="3" fill="${s(c)}" stroke="${v(c)}" stroke-width="1.4"/>` + tx(x + 14, 28.6, t, 6, 'var(--ink)', 'text-anchor="middle" font-weight="700"');
        o += `<circle cx="${x + 24}" cy="50" r="4" fill="var(--surface)" stroke="${v('purple')}" stroke-width="1.4"/><path d="M${x + 21.6} 50h4.8M${x + 24} 47.6v4.8" stroke="${v('purple')}" stroke-width="1.2"/>`;
      });
      o += tx(81, 66, 'residual stream', 6, v('purple'), 'text-anchor="middle" font-weight="700"');
      [['blue', 0.58], ['clear', 0.2], ['dark', 0.12]].forEach(([t, p], i) => { const x = 122 + i * 12; o += `<rect class="pop" style="--i:${6 + i}" x="${x}" y="${f1(84 - p * 90)}" width="9" height="${f1(p * 90)}" fill="${v(i ? 'slate' : 'orange')}" fill-opacity="${i ? 0.5 : 1}"/>`; });
      o += tx(138, 92, 'blue · clear · dark', 4.8, 'var(--ink)', 'text-anchor="middle"');
      return B('blue', o);
    },
    regression: () => {
      // a real least-squares fit and a Huber fit (iteratively reweighted) on ten points with one outlier
      const P = []; for (let i = 0; i < 10; i++) { const x = 16 + i * 14; P.push([x, 76 - 0.42 * (x - 16) + (R(i + 70) - 0.5) * 8]); }
      P.push([128, 88]);
      const fit = w => { let sw = 0, sx = 0, sy = 0, sxx = 0, sxy = 0; P.forEach(([x, y], i) => { sw += w[i]; sx += w[i] * x; sy += w[i] * y; sxx += w[i] * x * x; sxy += w[i] * x * y; }); const b = (sw * sxy - sx * sy) / (sw * sxx - sx * sx); return [(sy - b * sx) / sw, b]; };
      const ls = fit(P.map(() => 1)); let hb = ls;
      for (let it = 0; it < 30; it++) hb = fit(P.map(([x, y]) => { const r = Math.abs(y - hb[0] - hb[1] * x); return r <= 4 ? 1 : 4 / r; }));
      const at = (m, x) => m[0] + m[1] * x;
      let o = '';
      P.forEach(([x, y]) => (o += `<line x1="${x}" y1="${f1(y)}" x2="${x}" y2="${f1(at(hb, x))}" stroke="${v('slate')}" stroke-opacity=".6"/>`));
      o += `<path d="M8 ${f1(at(ls, 8))}L152 ${f1(at(ls, 152))}" stroke="${v('rose')}" stroke-width="2" stroke-dasharray="5 3"/>`;
      o += draw(`M8 ${f1(at(hb, 8))}L152 ${f1(at(hb, 152))}`, 'green', 2.4);
      P.forEach(([x, y], i) => (o += dot(x, y, i === 10 ? 4.4 : 3.4, i === 10 ? 'rose' : 'blue', i)));
      o += tx(8, 12, 'least squares', 6.6, v('rose'), 'font-weight="700"') + tx(8, 21, 'Huber', 6.6, v('green'), 'font-weight="700"');
      return B('gold', o);
    },
    bayes: () => {
      const base = 82, prior = gauss(70, 34, 28, base), lik = gauss(104, 20, 40, base), post = gauss(94, 14, 62, base);
      let o = `<rect x="67" y="10" width="54" height="${base - 10}" fill="${v('purple')}" fill-opacity=".07"/>`;
      o += `<path d="M6 ${base}${pd(post).replace('M', 'L')}L154 ${base}Z" fill="${v('purple')}" fill-opacity=".22"/>`;
      o += `<path d="${pd(prior)}" fill="none" stroke="${v('slate')}" stroke-width="1.8" stroke-dasharray="4 3"/>`;
      o += draw(pd(lik), 'gold', 1.8) + draw(pd(post), 'purple', 2.6);
      o += `<line x1="6" y1="${base}" x2="154" y2="${base}" stroke="${v('slate')}"/>`;
      [86, 96, 104, 110, 100].forEach((x, i) => (o += `<circle class="pop" style="--i:${i}" cx="${x}" cy="${base + 6}" r="2.6" fill="${v('gold')}"/>`));
      [['prior', 'slate', 10], ['likelihood', 'gold', 20], ['posterior', 'purple', 30]].forEach(([t, c, y]) => (o += tx(10, y, t, 6.8, v(c), 'font-weight="700"')));
      return B('blue', o);
    },
    pinn: () => {
      // the damped spring of section 9.4, u = e^(−1.5t)(cos ωt + (1.5/ω) sin ωt), ω = √(225 − 2.25): measured up to
      // t = 0.36 (gold dots); the physics-informed curve (blue) follows the motion, the data-only one (orange) wanders off.
      // DATA_ONLY: the lab's network A after its 30,000 steps (λ = 0, 10 measurements), sampled at t = 0, 1/24, …, 1
      const DATA_ONLY = [1, 0.818, 0.367, -0.158, -0.574, -0.731, -0.604, -0.287, 0.09, 0.427, 0.675, 0.826, 0.896, 0.908, 0.887, 0.851, 0.809, 0.768, 0.731, 0.697, 0.668, 0.641, 0.618, 0.597, 0.579];
      const om = Math.sqrt(225 - 2.25), U = t => Math.exp(-1.5 * t) * (Math.cos(om * t) + (1.5 / om) * Math.sin(om * t));
      const X = t => 8 + 144 * t, Y = u => 50 - 30 * u, REACH = 0.36, N = 120;
      const pts = f => { const p = []; for (let i = 0; i <= N; i++) { const t = i / N; p.push([X(t), Y(f(t))]); } return p; };
      let o = `<rect x="${X(0)}" y="8" width="${f1(X(REACH) - X(0))}" height="80" fill="${v('gold')}" fill-opacity=".16"/>`;
      o += `<line x1="6" y1="50" x2="154" y2="50" stroke="${v('slate')}" stroke-opacity=".45"/>`;
      o += draw(pd(DATA_ONLY.map((u, i) => [X(i / 24), Y(u)])), 'orange', 2);
      o += draw(pd(pts(U)), 'blue', 2.4);
      for (let i = 0; i < 10; i++) { const t = REACH * i / 9; o += dot(X(t), Y(U(t)), 2.8, 'slate', i); }
      for (let i = 0; i < 12; i++) { const x = X(i / 11); o += `<path class="pop" style="--i:${10 + i}" d="M${f1(x)} 85l-2.6 5h5.2z" fill="${v('blue')}"/>`; }
      o += tx(152, 14, 'u″ + c u′ + k u = 0', 7.4, v('blue'), 'text-anchor="end" font-weight="700"');
      o += tx(X(REACH) + 3, 22, 'measured', 6, 'var(--ink)', 'font-weight="600"');
      return B('teal', o);
    },
    explain: () => {
      // left: an exact Shapley waterfall of section 4.15's model f = 50 + 6T + 4P + 3TS at T = 1.5, P = −0.5, S = 1 over its
      // four background days (computed here over all coalitions); right: ICE curves of y = 3x₁ + 2x₁x₂ along x₂ and their
      // nearly flat average, the partial dependence
      const BG = [[-1, -1, -1], [-1, 1, 1], [1, -1, 1], [1, 1, -1]], x = [1.5, -0.5, 1], f = z => 50 + 6 * z[0] + 4 * z[1] + 3 * z[0] * z[2];
      const val = m => BG.reduce((t, b) => t + f(b.map((u, j) => ((m >> j) & 1 ? x[j] : u))), 0) / BG.length, fa = n => (n < 2 ? 1 : n * fa(n - 1));
      const phi = [0, 1, 2].map(j => { let t = 0; for (let m = 0; m < 8; m++) if (!((m >> j) & 1)) { const k = [0, 1, 2].filter(i => (m >> i) & 1).length; t += fa(k) * fa(2 - k) / 6 * (val(m | (1 << j)) - val(m)); } return t; });
      const base = val(0), ord = [0, 2, 1], X = u => 22 + (u - 48) * 3.7;
      let o = '', cum = base;
      o += tx(6, 16, 'E f', 6.4, 'var(--ink)', 'font-weight="700"') + `<circle cx="${f1(X(base))}" cy="13.5" r="2.4" fill="var(--ink)"/>`;
      ord.forEach((j, k) => {
        const y = 22 + k * 15, a = X(Math.min(cum, cum + phi[j])), w = Math.abs(X(cum + phi[j]) - X(cum));
        o += `<line x1="${f1(X(cum))}" y1="${y - 6}" x2="${f1(X(cum))}" y2="${y}" stroke="${v('slate')}" stroke-dasharray="1.5 1.5"/>`;
        o += `<rect class="pop" style="--i:${k}" x="${f1(a)}" y="${y}" width="${f1(w)}" height="9" rx="1.5" fill="${v('blue')}" fill-opacity="${phi[j] >= 0 ? 0.85 : 0.15}" stroke="${v('blue')}"${phi[j] < 0 ? ' stroke-dasharray="2.5 1.5"' : ''}/>`;
        o += tx(6, y + 7, ['T', 'P', 'S'][j], 6.4, 'var(--ink)', 'font-weight="700"') + tx(f1(Math.max(a + w, X(cum)) + 2.5), y + 7, (phi[j] >= 0 ? '+' : '−') + Math.abs(phi[j]).toFixed(2).replace(/\.?0+$/, ''), 5.6, v('blue'), 'font-weight="700"');
        cum += phi[j];
      });
      o += tx(6, 76, 'f(x)', 6.4, 'var(--ink)', 'font-weight="700"') + `<circle class="pop" style="--i:3" cx="${f1(X(cum))}" cy="73.5" r="2.8" fill="var(--ink)"/>` + tx(f1(X(cum)) - 3, 86, cum.toFixed(1), 6, 'var(--ink)', 'text-anchor="end" font-weight="700"');
      const xs = [-1.2, -0.7, -0.3, 0.2, 0.6, 1.1], Z = z => 110 + (z + 1.5) * 14.7, Yv = u => 50 - u * 5.2;
      o += `<line x1="108" y1="50" x2="156" y2="50" stroke="${v('slate')}" stroke-opacity=".45"/>`;
      xs.forEach(x1 => (o += `<path d="M${f1(Z(-1.5))} ${f1(Yv(3 * x1 + 2 * x1 * -1.5))}L${f1(Z(1.5))} ${f1(Yv(3 * x1 + 2 * x1 * 1.5))}" stroke="${v('slate')}" stroke-opacity=".6" stroke-width="1"/>`));
      const mx = xs.reduce((s, t) => s + t, 0) / xs.length;
      o += draw(`M${f1(Z(-1.5))} ${f1(Yv(3 * mx - 3 * mx))}L${f1(Z(1.5))} ${f1(Yv(3 * mx + 3 * mx))}`, 'orange', 2.6);
      o += tx(133, 12, 'ICE and PD of x₂', 6, v('orange'), 'text-anchor="middle" font-weight="700"');
      return B('blue', o);
    },
    calibrate: () => {
      // left: a reliability diagram of 600 examples of an overconfident classifier (true chance σ(s/2.2)): rose bars are
      // what happened in each raw-probability bin; blue dots are the same examples after temperature scaling, T fitted
      // here by Newton's method on 1/T. Right: a split conformal band (section 8.3's process) whose width grows with x.
      const sg = z => 1 / (1 + Math.exp(-z)), S = [], Y = [];
      for (let i = 0; i < 600; i++) { const s = 0.3 + 2.6 * Math.sqrt(-2 * Math.log(Math.max(1e-9, R(i + 300)))) * Math.cos(2 * Math.PI * R(i + 1300)); S.push(s); Y.push(R(i + 2300) < sg(s / 2.2) ? 1 : 0); }
      let be = 1;
      for (let it = 0; it < 25; it++) { let g = 0, h = 0; S.forEach((s, i) => { const q = sg(be * s); g += (q - Y[i]) * s; h += q * (1 - q) * s * s; }); be -= g / h; }
      const bins = (f, M) => { const B0 = Array.from({ length: M }, () => [0, 0, 0]); S.forEach((s, i) => { const p = f(s), k = Math.min(M - 1, Math.floor(p * M)); B0[k][0]++; B0[k][1] += p; B0[k][2] += Y[i]; }); return B0.filter(b => b[0] >= 8).map(b => [b[1] / b[0], b[2] / b[0]]); };
      const X = p => 10 + 84 * p, Yp = f => 88 - 76 * f;
      let o = `<path d="M${X(0)} ${Yp(0)}L${X(1)} ${Yp(1)}" stroke="var(--ink)" stroke-opacity=".5" stroke-dasharray="3 2.5"/>`;
      bins(sg, 8).forEach(([c, fr], k) => { const x0 = X(Math.floor(c * 8) / 8) + 1; o += `<rect class="pop" style="--i:${k}" x="${f1(x0)}" y="${f1(Yp(fr))}" width="8.5" height="${f1(88 - Yp(fr))}" fill="${v('rose')}" fill-opacity=".55" stroke="${v('rose')}"/>`; });
      const cal = bins(s => sg(be * s), 8);
      o += draw(pd(cal.map(([c, fr]) => [X(c), Yp(fr)])), 'blue', 2);
      cal.forEach(([c, fr], k) => (o += dot(X(c), Yp(fr), 2.8, 'blue', k + 8)));
      o += tx(12, 12, 'T = ' + (1 / be).toFixed(1), 7, v('blue'), 'font-weight="700"');
      const fx = x => 3 + 2 * Math.sin(0.6 * x) + 0.3 * x, sd = x => 0.15 + 0.12 * x, U = x => 108 + 4.6 * x, V = y => 92 - 9 * y;
      const xs = Array.from({ length: 21 }, (_, i) => i / 2), q = 1.64;
      o += `<path d="${pd(xs.map(x => [U(x), V(fx(x) + q * sd(x))]))}L${pd(xs.slice().reverse().map(x => [U(x), V(fx(x) - q * sd(x))])).slice(1)}Z" fill="${v('purple')}" fill-opacity=".2" stroke="${v('purple')}" stroke-width=".8"/>`;
      o += draw(pd(xs.map(x => [U(x), V(fx(x))])), 'purple', 1.6);
      for (let i = 0; i < 14; i++) { const x = 10 * R(i + 900), z = 1.9 * (R(i + 950) - 0.5) * 2, y = fx(x) + z * sd(x); o += (Math.abs(z) <= q ? dot : box)(U(x), V(y), 1.8, Math.abs(z) <= q ? 'teal' : 'rose', 16 + i); }
      o += tx(131, 12, 'ŷ ± q̂ σ̂(x)', 6.4, v('purple'), 'text-anchor="middle" font-weight="700"');
      return B('purple', o);
    }
  };


  /* placeholder image for a lab that is not built yet (ready: false): a dashed frame in the lab's color */
  const SOON = (c, t) => B(c, `<rect x="22" y="18" width="116" height="60" rx="8" fill="var(--surface)" fill-opacity=".55" stroke="${v(c)}" stroke-width="1.4" stroke-dasharray="4 3"/>` + tx(80, 45, t, 9, v(c), 'text-anchor="middle" font-weight="700"') + tx(80, 60, 'coming soon', 7, v(c), 'text-anchor="middle"'));


  window.PG_TOPICS = [
    ['supervised', 'Supervised learning'], ['optimization', 'Optimization'], ['unsupervised', 'Unsupervised learning'],
    ['deep', 'Deep learning'], ['rl', 'Reinforcement learning and search'], ['generative', 'Generative models'],
    ['language', 'Language models'], ['probability', 'Probability and Bayesian methods']
  ];

  window.PG_CATALOG = [
    { slug: 'classify', ready: true, topic: 'supervised', title: 'Classifier studio', uses: ['data', 'classify-views'],
      tagline: 'Compare ten classifiers on the same points and see why each one decides.',
      blurb: 'Draw two or three classes, or bring your own table, then compare ten classifiers on the same points. Click any point or any place on the plane and the Inspector shows exactly why the model decided as it did; five explain modes add a block diagram of each method, the evidence behind a prediction, a step-by-step replay, a map of the methods, a two-method showdown and a guessing game.',
      methods: ['logistic regression', 'k-nearest neighbors', 'naive Bayes', 'LDA', 'QDA', 'decision tree', 'random forest', 'AdaBoost', 'gradient boosting', 'linear SVM', 'kernel SVM'],
      notes: ['4.3', '4.7', '4.8', '4.9', '4.10', '4.11', '4.14'],
      thumb: TH.classify() },

    { slug: 'optimize', ready: true, topic: 'optimization', title: 'Optimizer arena',
      tagline: 'Race seven optimizers across famous loss surfaces, one step at a time.',
      blurb: 'Race gradient descent, momentum, Nesterov, AdaGrad, RMSProp, Adam and Newton\'s method across famous loss surfaces in 2-D and 3-D. Click any step to see the update with its numbers. Three modes look inside one update as a block diagram, replay it box by box, or ask you to guess the winner before the race.',
      methods: ['gradient descent', 'stochastic gradient descent', 'momentum', 'Nesterov', 'AdaGrad', 'RMSProp', 'Adam', 'Newton\'s method'],
      notes: ['4.2', '7.2', '7.6', '7.7'],
      thumb: TH.optimize() },

    { slug: 'neural', ready: true, topic: 'deep', title: 'Neural network lab', uses: ['data'],
      tagline: 'Build and train a network, and watch backpropagation step by step.',
      blurb: 'Build a network layer by layer and train it in your browser, on the given data or your own table. Click a neuron to see what it has learned, click a connection to see its weight and gradient, and watch backpropagation one step at a time. Three modes add a block diagram of the forward pass, backpropagation replayed step by step, and a guessing game.',
      methods: ['multilayer perceptron', 'activations', 'initialization', 'backpropagation', 'L2 and dropout', 'SGD, momentum and Adam', 'vanishing gradients'],
      notes: ['6.2', '6.3', '7.1', '7.4', '7.5', '8.1'],
      thumb: TH.neural() },

    { slug: 'cluster', ready: true, topic: 'unsupervised', title: 'Clustering lab', uses: ['data'],
      tagline: 'Run six clustering methods on the same points, step by step.',
      blurb: 'Run k-means, Gaussian mixtures, DBSCAN (density-based clustering), agglomerative clustering, mean shift and spectral clustering on the same points, step by step. Click a point to see its distances, responsibilities or neighborhood, or load your own table. Four modes show why a point is in its cluster, replay each method step by step, pit two methods against each other and ask you to guess first.',
      methods: ['k-means', 'k-means++', 'Gaussian mixture (EM)', 'DBSCAN', 'agglomerative', 'mean shift', 'spectral clustering', 'silhouette and adjusted Rand index'],
      notes: ['5.1', '5.2', '5.3', '5.4'],
      thumb: TH.cluster() },

    { slug: 'dimred', ready: true, topic: 'unsupervised', title: 'Dimensionality reduction lab', uses: ['data'],
      tagline: 'Flatten a Swiss roll and digits into two dimensions with four methods.',
      blurb: 'Unroll a Swiss roll and squeeze digits into two dimensions with principal component analysis (PCA), multidimensional scaling (MDS), Isomap and t-SNE (t-distributed stochastic neighbor embedding) side by side. Brush a neighborhood and see which neighbors each method keeps, loses or invents, or load your own table. Four modes open each method as a block diagram, replay it step by step, pit two methods against each other and ask you to guess which keeps the most neighbors.',
      methods: ['PCA', 'SVD reconstruction', 'MDS', 'Isomap', 't-SNE'],
      notes: ['5.6', '5.7'],
      thumb: TH.dimred() },

    { slug: 'rl', ready: true, topic: 'rl', title: 'Grid world lab',
      tagline: 'Paint a grid world and watch six reinforcement learning methods solve it.',
      blurb: 'Paint walls, traps, wind and rewards, then watch value iteration, policy iteration, Monte Carlo, SARSA (state, action, reward, state, action), Q-learning and Dyna-Q solve it. Click a cell to see its Bellman backup with the numbers. Four modes add the backup as a block diagram, a step-by-step replay, a two-method showdown and a game: guess the learned arrow.',
      methods: ['value iteration', 'policy iteration', 'Monte Carlo control', 'SARSA', 'Q-learning', 'expected SARSA', 'Dyna-Q', 'policy evaluation'],
      notes: ['10.1', '10.2', '10.3'],
      thumb: TH.rl() },

    { slug: 'search', ready: true, topic: 'rl', title: 'Search and planning lab',
      tagline: 'Draw a maze and race five search algorithms, A* included, to the goal.',
      blurb: 'Draw a maze, place weights and mud, and race breadth-first, depth-first, uniform-cost, greedy best-first and A* search. Edit the heuristic and watch the frontier change; click a cell to see its f = g + h. A game-tree mode shows minimax and alpha-beta pruning. Four modes explain why each cell is expanded, replay the search step by step, race two searches on one maze and ask you to guess the next cell.',
      methods: ['breadth-first search', 'depth-first search', 'uniform-cost search', 'greedy best-first', 'A*', 'weighted A*', 'bidirectional BFS', 'minimax', 'alpha-beta pruning'],
      notes: ['1.1'],
      thumb: TH.search() },

    { slug: 'generative', ready: true, topic: 'generative', title: 'Diffusion and generative lab', uses: ['data'],
      tagline: 'Generate 2-D samples five ways and follow a particle back through diffusion.',
      blurb: 'Pick a 2-D target shape, or bring your own 2-D table, and generate samples five ways: a Gaussian mixture, kernel density, a generative adversarial network (GAN), a variational autoencoder (VAE) and diffusion. Pin a particle and follow its reverse diffusion path, arrow by arrow. Four modes take one diffusion step apart, replay it, race two settings, or ask you to guess where a particle lands.',
      methods: ['Gaussian mixture sampling', 'kernel density', 'GAN', 'VAE', 'diffusion (DDPM, probability-flow ODE)', 'score function'],
      notes: ['12.1', '12.2', '12.3', '12.4'],
      thumb: TH.generative() },

    { slug: 'cnn', ready: true, topic: 'deep', title: 'Convolution lab',
      tagline: 'Slide a kernel over an image and see every product behind an output pixel.',
      blurb: 'Draw a digit or pick an image, choose or edit a kernel, and set stride, padding and pooling. Click an output pixel to light up its receptive field and see every product in its sum. Four modes open one pixel\'s block diagram, replay it step by step, pit two kernels against each other and let you guess what a kernel finds; or load your own picture.',
      methods: ['2-D convolution', 'stride and padding', 'edge and blur kernels', 'max and average pooling', 'receptive fields', 'feature maps', 'dilation', 'learning a kernel'],
      notes: ['9.1'],
      thumb: TH.cnn() },

    { slug: 'language', ready: true, topic: 'language', title: 'Tokens and decoding lab',
      tagline: 'Build a tokenizer, train a small model and generate text five ways.',
      blurb: 'Watch byte-pair encoding build a vocabulary merge by merge, train a small n-gram model on a text, then generate with greedy, beam search, temperature, top-k and top-p. Click a token to see the distribution it came from. Three modes take one decoding step apart: a block diagram from logits to the sampled token, a step-by-step replay, and a game where you guess the next token.',
      methods: ['byte-pair encoding', 'n-gram language model', 'greedy decoding', 'beam search', 'temperature', 'top-k', 'top-p (nucleus)', 'min-p', 'repetition penalty'],
      notes: ['11.1', '11.9'],
      thumb: TH.language() },

    { slug: 'attention', ready: true, topic: 'language', title: 'Attention lab',
      tagline: 'Train a small transformer and watch its attention learn the pattern.',
      blurb: 'Train a small transformer (one or two blocks) in your browser on a small task, such as reversing or sorting a sequence, and watch its attention learn the pattern. Click any attention cell to trace query, key, softmax and the weighted sum of values. Four modes follow one query through a head: a block diagram with the real numbers, a step-by-step replay, a showdown of two settings and a guessing game.',
      methods: ['queries, keys and values', 'scaled dot-product attention', 'softmax', 'causal mask', 'multi-head attention', 'positional encoding', 'layer norm', 'residual stream'],
      notes: ['11.2', '11.3', '11.4', '11.5'],
      thumb: TH.attention() },

    { slug: 'gpt', ready: true, topic: 'language', title: 'Inside a GPT',
      tagline: 'Follow your prompt through a real pretrained transformer in your browser.',
      blurb: 'Type a prompt and follow it through a real, pretrained generative pre-trained transformer (GPT) that runs in your browser: tokens, embeddings, every attention head, the multilayer perceptron, the residual stream and the next-token probabilities. Click anything to see its numbers. Four modes add a guided tour, a block diagram of one transformer block, why the model chose this token, and a game: guess the next token.',
      methods: ['byte-pair encoding', 'token and position embeddings', 'layer norm', 'queries, keys and values', 'causal multi-head attention', 'multilayer perceptron', 'residual stream', 'logits and softmax', 'temperature, top-k and top-p'],
      notes: ['11.1', '11.2', '11.3', '11.5', '11.9', '11.12'],
      thumb: TH.gpt() },

    { slug: 'regression', ready: true, topic: 'supervised', title: 'Regression lab', uses: ['data'],
      tagline: 'Drag points and outliers, and compare seven regression models.',
      blurb: 'Drag points and outliers, then compare least squares, ridge, lasso, Huber, polynomial, k-nearest-neighbor and tree regression. See the residuals, the leverage of each point and the bias and variance of each model, or load your own table. Four modes break a prediction into its parts, build it step by step, pit two models against each other and ask you to guess before they show.',
      methods: ['least squares', 'polynomial features', 'ridge', 'lasso', 'Huber (robust)', 'k-NN regression', 'regression tree', 'bias and variance', 'elastic net', 'radial basis features'],
      notes: ['4.1', '4.6', '4.12'],
      thumb: TH.regression() },

    { slug: 'bayes', ready: true, topic: 'probability', title: 'Bayesian inference and sampling lab',
      tagline: 'Update a belief one observation at a time and sample hard distributions.',
      blurb: 'Update a belief one observation at a time, fit a Gaussian process and watch its uncertainty shrink, and sample hard distributions with Metropolis-Hastings, Gibbs and Hamiltonian Monte Carlo. Scrub to any proposal to see why it was accepted. Three modes add Bayes\' rule as a block diagram with the numbers, a step-by-step replay and a guessing game, and you can update on your own observations.',
      methods: ['Bayes\' rule', 'conjugate priors', 'Gaussian process regression', 'Metropolis-Hastings', 'Gibbs sampling', 'Hamiltonian Monte Carlo', 'Langevin (MALA)'],
      notes: ['2.4', '2.5', '4.11', '8.3'],
      thumb: TH.bayes() },

    // scripts: files loaded before the lab's own (the math of section 9.4, window.C9P)
    { slug: 'pinn', ready: true, topic: 'deep', title: 'Physics-informed networks', uses: ['data'], scripts: ['js/widgets-ch09b.js'],
      tagline: 'Teach a network the equation of a spring and watch it fill the gaps.',
      blurb: 'A damped spring, a few measurements and two small networks: one learns from the data alone, the other also pays for breaking the equation of motion. Set the physics weight, the collocation points and the measurements, then train and see which one gets the motion right where nothing was measured. Switch to the inverse problem and the network learns the unknown damping, also from your own table of time and displacement. Two modes open the loss as a block diagram with a replay and ask you to guess before you train.',
      methods: ['physics-informed neural network (PINN)', 'equation residual', 'collocation points', 'start conditions', 'inverse problem', 'Adam'],
      notes: ['9.4'],
      thumb: TH.pinn() },

    // scripts: section 4.15's explainability math (window.Widgets.c4xplib), reused for v(S) and the Shapley orders
    { slug: 'explain', ready: true, topic: 'supervised', title: 'Explainability lab', uses: ['data'], scripts: ['js/widgets-ch04f.js'],
      tagline: 'Ask a trained model what it relies on, and why it made one prediction.',
      blurb: 'Train linear regression, boosted trees or k-nearest neighbors on a table whose truth is known, or on your own, then explain the model. Globally: shuffle one column at a time to see how much the error rises (permutation importance) and follow partial dependence with every row\'s individual conditional expectation (ICE) curve. Locally: exact Shapley values of one prediction from all coalitions, as a waterfall, against a LIME (Local Interpretable Model-agnostic Explanations) line fitted around the row. Switch on a near-copy of a feature or a leaky column and watch the explanations change. Four modes build a Shapley value coalition by coalition, replay one shuffle, show LIME\'s samples up close, and ask you to guess first.',
      methods: ['permutation importance', 'partial dependence', 'ICE curves', 'Shapley values (SHAP)', 'LIME', 'correlated features', 'leakage'],
      notes: ['4.15', '4.9', '4.14'],
      thumb: TH.explain() },

    // scripts: section 8.3's math (window.Widgets.c8callib): the conformal model, its data and the threshold
    { slug: 'calibrate', ready: true, topic: 'probability', title: 'Calibration and conformal lab', uses: ['data'], scripts: ['js/widgets-ch08.js'],
      tagline: 'Check whether “80% sure” comes true 80% of the time, then get bands with a guarantee.',
      blurb: 'Check a classifier\'s probabilities with a reliability diagram, the expected calibration error (ECE), the Brier score and the log loss, then repair them on validation data with temperature scaling, Platt scaling and isotonic regression, fitted step by step and compared side by side. In the second part, split conformal prediction turns any regression model into bands with a guaranteed hit rate: choose the miss rate, the calibration set and the score, and repeat random splits to watch the guarantee hold on average. Bring your own labels and probabilities, or your own measurements. Two modes open the math as a block diagram with a replay and ask you to guess first.',
      methods: ['reliability diagram', 'expected calibration error (ECE)', 'Brier score', 'log loss', 'temperature scaling', 'Platt scaling', 'isotonic regression (PAV)', 'split conformal prediction', 'scaled conformal scores'],
      notes: ['4.3', '4.10', '8.3'],
      thumb: TH.calibrate() },

    // coming soon (instructor, Dec 8, 2026): placeholders for labs to be built later, in build order
    { slug: 'evaluate', ready: false, topic: 'supervised', title: 'Evaluation and overfitting lab',
      tagline: 'Move a threshold, read the confusion matrix and watch overfitting appear.',
      blurb: 'Move the decision threshold and read the confusion matrix, ROC and precision-recall curves; run k-fold cross-validation; drag a complexity slider to trace the bias-variance U-curve; and see how dropout and early stopping hold overfitting back.',
      methods: ['threshold and confusion matrix', 'ROC curve', 'precision-recall curve', 'k-fold cross-validation', 'bias-variance trade-off', 'dropout', 'early stopping'],
      notes: ['3.5', '4.4', '4.5', '4.12', '8.1', '8.2'],
      thumb: SOON('blue', 'Evaluation') },

    { slug: 'privacy', ready: false, topic: 'supervised', title: 'Privacy-preserving learning lab',
      tagline: 'Train across clients without sharing data, and add noise with a privacy budget.',
      blurb: 'Federated averaging (FedAvg) with clients whose data differ; the Laplace and Gaussian mechanisms with a privacy budget (epsilon) slider and a neighbouring-dataset toggle; and differentially private SGD (DP-SGD) with clipping and noise, with an optional membership-inference check.',
      methods: ['federated averaging (FedAvg)', 'non-IID clients', 'differential privacy', 'Laplace and Gaussian mechanisms', 'DP-SGD', 'membership inference'],
      notes: [],
      thumb: SOON('slate', 'Privacy') },

    { slug: 'rag', ready: false, topic: 'language', title: 'Retrieval and RAG lab',
      tagline: 'Chunk and embed documents, search them, and see what goes into the prompt.',
      blurb: 'Chunk and embed short documents, search an embedding map, choose the similarity and top-k, and see exactly what retrieval-augmented generation (RAG) puts into the prompt.',
      methods: ['chunking', 'embeddings', 'cosine similarity', 'top-k retrieval', 'retrieval-augmented generation (RAG)'],
      notes: ['13.3', '13.4'],
      thumb: SOON('teal', 'Retrieval') },

    { slug: 'sequence', ready: false, topic: 'deep', title: 'Sequence models lab',
      tagline: 'Unroll an RNN, LSTM or GRU step by step and watch its gates and gradients.',
      blurb: 'Unroll a recurrent neural network (RNN), a long short-term memory (LSTM) or a gated recurrent unit (GRU) step by step; watch the gates and the gradient norms; and train on memory and sine-wave tasks.',
      methods: ['recurrent neural network (RNN)', 'LSTM', 'GRU', 'gates', 'vanishing and exploding gradients', 'backpropagation through time'],
      notes: ['9.2', '7.4'],
      thumb: SOON('purple', 'Sequences') },

    { slug: 'agents', ready: false, topic: 'language', title: 'Agents and tool calling lab',
      tagline: 'Run a plan, tool, observe loop and see what a broken tool or an injection does.',
      blurb: 'A simulated agent loop: plan, call a tool, observe the result, repeat. Pick the tools it may use, then inject a tool error or a prompt injection and see how the agent copes.',
      methods: ['agent loop', 'tool calling', 'planning', 'observations', 'tool errors', 'prompt injection'],
      notes: ['13.5', '13.6', '13.7'],
      thumb: SOON('orange', 'Agents') },

    { slug: 'fairness', ready: false, topic: 'supervised', title: 'Fairness and bias lab',
      tagline: 'Compare error rates across groups with one threshold or one per group.',
      blurb: 'Compare per-group error rates, demographic parity and equalized odds, and see what changes when you use one threshold for everyone or one threshold per group.',
      methods: ['per-group error rates', 'demographic parity', 'equalized odds', 'group thresholds'],
      notes: ['1.4'],
      thumb: SOON('rose', 'Fairness') },

    { slug: 'graph', ready: false, topic: 'deep', title: 'Graph neural network lab',
      tagline: 'Edit a small graph, step through message passing and train a node classifier.',
      blurb: 'Edit a small graph, step through message passing layer by layer, train a node classifier, and see over-smoothing when the network gets too deep.',
      methods: ['graph neural network (GNN)', 'message passing', 'node classification', 'over-smoothing'],
      notes: ['9.3'],
      thumb: SOON('green', 'Graphs') },

    { slug: 'vaegan', ready: false, topic: 'generative', title: 'VAE and GAN lab',
      tagline: 'Explore a VAE latent space and watch a GAN generator and discriminator compete.',
      blurb: 'Deeper views of two generative models: the latent space of a variational autoencoder (VAE) with a beta slider and interpolation, and the generator and discriminator losses of a generative adversarial network (GAN) over training, with mode collapse.',
      methods: ['VAE latent space', 'beta-VAE', 'latent interpolation', 'GAN losses', 'mode collapse'],
      notes: ['12.2', '12.3'],
      thumb: SOON('gold', 'VAE and GAN') },
  ];
})();
