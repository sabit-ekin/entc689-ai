/* Chapter 11, section 11.6 (evaluating generative models).
     Widgets.c11pr    real data (four clusters) against a generated set whose mode coverage, spread and share of
                      junk points you control; live k-nearest-neighbor precision and recall (Kynkäänniemi et al.,
                      2019) and the Fréchet distance between Gaussian fits, the idea behind FID
     Widgets.c11fid   the Fréchet distance between two 2-D Gaussians drawn as ellipses: shift, scale and rotate
                      the generated one and watch the mean term and the shape (covariance) term separately
   Contract: Widgets.NAME(el, ctx) -> { redraw(), onSlide(), destroy() }.
   Pure logic lives in Widgets.c11flib so it can be tested with node (require this file). */
(function () {
  'use strict';
  const root = typeof window !== 'undefined' ? window : globalThis;
  const W = (root.Widgets = root.Widgets || {});

  /* ================= pure logic ================= */
  function mulberry32(a) {
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function normal(rnd) {
    let u = 0; while (u === 0) u = rnd();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rnd());
  }
  // mean and covariance (divide by n - 1, as numpy.cov does) of 2-D points
  function gaussFit(P) {
    const n = P.length; let mx = 0, my = 0;
    P.forEach(([x, y]) => { mx += x; my += y; }); mx /= n; my /= n;
    let a = 0, b = 0, c = 0;
    P.forEach(([x, y]) => { a += (x - mx) ** 2; b += (x - mx) * (y - my); c += (y - my) ** 2; });
    const d = Math.max(n - 1, 1);
    return { m: [mx, my], S: [[a / d, b / d], [b / d, c / d]] };
  }
  // Fréchet distance between N(m1, S1) and N(m2, S2) in 2-D.
  // tr sqrt(S1 S2) = sqrt(l1) + sqrt(l2) for the eigenvalues l of S1 S2, = sqrt(tr(S1 S2) + 2 sqrt(det S1 det S2)).
  function frechet2(m1, S1, m2, S2) {
    const mean = (m1[0] - m2[0]) ** 2 + (m1[1] - m2[1]) ** 2;
    const tr12 = S1[0][0] * S2[0][0] + S1[0][1] * S2[1][0] + S1[1][0] * S2[0][1] + S1[1][1] * S2[1][1];
    const det = (S1[0][0] * S1[1][1] - S1[0][1] * S1[1][0]) * (S2[0][0] * S2[1][1] - S2[0][1] * S2[1][0]);
    const trSqrt = Math.sqrt(Math.max(tr12 + 2 * Math.sqrt(Math.max(det, 0)), 0));
    const shape = Math.max(S1[0][0] + S1[1][1] + S2[0][0] + S2[1][1] - 2 * trSqrt, 0);
    return { mean, shape, total: mean + shape };
  }
  const dist = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1]);
  // radius of each point's ball: the distance to its k-th nearest other point of the same set
  function knnRadii(P, k) {
    return P.map((p, i) => {
      const d = []; for (let j = 0; j < P.length; j++) if (j !== i) d.push(dist(p, P[j]));
      d.sort((a, b) => a - b); return d[k - 1];
    });
  }
  // which points of Q fall inside at least one ball (center P[j], radius R[j])
  function covered(Q, P, R) {
    return Q.map(q => { for (let j = 0; j < P.length; j++) if (dist(q, P[j]) <= R[j]) return true; return false; });
  }
  const CENTERS = [[-1.7, 1.1], [1.7, 1.1], [1.7, -1.1], [-1.7, -1.1]], SIG = 0.38, BOX = [3.2, 2.3], K = 3;
  function realSet(n, seed) {
    const r = mulberry32(seed), P = [];
    for (let i = 0; i < n; i++) { const c = CENTERS[i % 4]; P.push([c[0] + SIG * normal(r), c[1] + SIG * normal(r)]); }
    return P;
  }
  // the random numbers behind a generated set, drawn once so the sliders move the same points smoothly
  function genBase(n, seed) {
    const r = mulberry32(seed), B = [];
    for (let i = 0; i < n; i++) B.push({ z: [normal(r), normal(r)], u: r(), j: [(2 * r() - 1) * BOX[0], (2 * r() - 1) * BOX[1]] });
    return B;
  }
  // modes: how many of the four clusters the generator uses; spread: width as a multiple of the real width;
  // junk: share of points scattered anywhere in the box
  function genSet(B, modes, spread, junk) {
    return B.map((b, i) => {
      if (b.u < junk) return b.j.slice();
      const c = CENTERS[i % modes];
      return [c[0] + spread * SIG * b.z[0], c[1] + spread * SIG * b.z[1]];
    });
  }
  function evaluate(real, realR, gen) {
    const genR = knnRadii(gen, K);
    const inReal = covered(gen, real, realR), inGen = covered(real, gen, genR);
    const fr = gaussFit(real), fg = gaussFit(gen);
    return {
      precision: inReal.filter(Boolean).length / gen.length,
      recall: inGen.filter(Boolean).length / real.length,
      fd: frechet2(fr.m, fr.S, fg.m, fg.S), inReal, genR
    };
  }
  // c11fid: real N(0, diag(1, 0.3)); generated: mean (shift, 0), widths times k, rotated by angle (degrees)
  const REAL_S = [[1, 0], [0, 0.3]];
  function genCov(k, deg) {
    const t = deg * Math.PI / 180, c = Math.cos(t), s = Math.sin(t), a = k * k * 1, b = k * k * 0.3;
    return [[c * c * a + s * s * b, c * s * (a - b)], [c * s * (a - b), s * s * a + c * c * b]];
  }

  W.c11flib = { mulberry32, normal, gaussFit, frechet2, knnRadii, covered, realSet, genBase, genSet, evaluate, CENTERS, K, REAL_S, genCov };
  if (typeof document === 'undefined') return;

  /* ================= shared DOM helpers ================= */
  const G = () => root.GD;
  const css = n => G().css(n);
  const mk = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
  let uid = 0, seq = 0;
  if (!document.getElementById('c11f-style')) {
    const st = document.createElement('style'); st.id = 'c11f-style';
    st.textContent = `
.c11f canvas { width: 100%; display: block; }
.c11f-hint { font: 500 .78em var(--ui); color: var(--ink-2); margin-left: auto; }
.c11f-legend { display: flex; flex-wrap: wrap; gap: .3em 1em; font: 600 .76em var(--ui); color: var(--ink-2); margin-top: .35em; }
.c11f-legend i { display: inline-block; width: .8em; height: .8em; border-radius: 50%; vertical-align: -.08em; margin-right: .35em; box-sizing: border-box; }
.c11f-msg { font: 400 .8em/1.45 var(--ui); background: var(--sunk); border-radius: 6px; padding: .45em .6em; min-height: 5.9em; }
.c11f-msg b { color: var(--ink); }
.c11f-chk { display: flex; align-items: center; gap: .45em; font: 500 .8em var(--ui); color: var(--ink-2); margin: .1em 0 .3em; }
`;
    document.head.appendChild(st);
  }
  function shell(el, key, title, hint) {
    el.textContent = '';
    el.classList.add('c11f');
    const n = ++uid, id = s => `c11f${key}${n}-${s}`;
    const head = mk('div', 'bench-h'), b = mk('b');
    b.textContent = el.dataset.title || title;
    head.append(b, mk('span', 'c11f-hint', hint || ''));
    const body = mk('div', 'bench-b'), vis = mk('div'), panel = mk('div', 'panel');
    body.append(vis, panel);
    el.append(head, body);
    return { id, vis, panel };
  }
  function canvas(label) {
    const cv = mk('canvas');
    cv.setAttribute('role', 'img'); cv.setAttribute('aria-label', label);
    return cv;
  }
  function slider(ui, key, label, o, onInput) {
    const box = mk('div', 'ctl'), r = mk('div', 'r'), lab = mk('label', null, label), out = mk('output'), inp = mk('input');
    inp.type = 'range'; inp.id = ui.id(key);
    lab.htmlFor = inp.id; out.setAttribute('for', inp.id);
    inp.min = o.min; inp.max = o.max; inp.step = o.step; inp.value = o.value;
    const show = () => { out.textContent = o.fmt(+inp.value); };
    inp.addEventListener('input', () => { show(); onInput(+inp.value); });
    show();
    r.append(lab, out); box.append(r, inp); ui.panel.append(box);
    return { inp, set(v) { inp.value = v; show(); }, get: () => +inp.value };
  }
  function buttons(ui, list) {
    const row = mk('div', 'btns');
    list.forEach(([text, primary, fn]) => {
      const b = mk('button', 'btn' + (primary ? ' primary' : ''));
      b.type = 'button'; b.textContent = text; b.id = ui.id('b' + (++seq));
      b.addEventListener('click', fn); row.append(b);
    });
    ui.panel.append(row);
  }
  function metrics(ui, labels) {
    const box = mk('div', 'metrics');
    const out = labels.map(l => { const d = mk('div'), b = mk('b', null, '–'), s = mk('span', null, l); d.append(s, b); box.append(d); return b; });
    ui.panel.append(box);
    return out;
  }
  function legend(parent, items) {
    const lg = mk('div', 'c11f-legend');
    items.forEach(([tok, text, hollow]) => {
      const s = mk('span'), i = mk('i');
      i.style.background = hollow ? 'transparent' : `var(${tok})`;
      if (hollow) i.style.border = `2px solid var(${tok})`;
      s.append(i, document.createTextNode(text)); lg.append(s);
    });
    parent.append(lg);
  }

  /* ================= c11pr ================= */
  W.c11pr = function (el) {
    const L = W.c11flib, N = 160;
    const real = L.realSet(N, 61), realR = L.knnRadii(real, L.K);
    let seed = 7, base = L.genBase(N, seed), modes = 4, spread = 1, junk = 0, balls = false, res = null, gen = [];
    const ui = shell(el, 'pr', 'Precision, recall and FID', 'blue: real · orange: generated');
    const cv = canvas('Scatter plot of real points in four clusters and generated points. Generated points that fall off the real data are drawn hollow.');
    ui.vis.append(cv);
    legend(ui.vis, [['--p-blue', 'real data'], ['--p-orange', 'generated, realistic'], ['--p-orange', 'generated, off the data', true]]);
    const sm = slider(ui, 'm', 'clusters the generator covers', { min: 1, max: 4, step: 1, value: modes, fmt: v => v + ' of 4' }, v => { modes = v; update(); });
    const ss = slider(ui, 's', 'spread (× real width)', { min: 0.3, max: 3, step: 0.05, value: spread, fmt: v => v.toFixed(2) }, v => { spread = v; update(); });
    const sj = slider(ui, 'j', 'junk points', { min: 0, max: 0.6, step: 0.02, value: junk, fmt: v => Math.round(v * 100) + ' %' }, v => { junk = v; update(); });
    const lab = mk('label', 'c11f-chk'), chk = mk('input');
    chk.type = 'checkbox'; chk.id = ui.id('balls');
    lab.htmlFor = chk.id; lab.append(chk, document.createTextNode('show the balls around real points (k = 3)'));
    chk.addEventListener('change', () => { balls = chk.checked; draw(); });
    ui.panel.append(lab);
    const set = (mm, s, j) => { modes = mm; spread = s; junk = j; sm.set(mm); ss.set(s); sj.set(j); update(); };
    buttons(ui, [['Good model', false, () => set(4, 1, 0)], ['Mode collapse', false, () => set(1, 1, 0)], ['Blurry', false, () => set(4, 2.4, 0)],
                 ['New samples', true, () => { seed++; base = L.genBase(N, seed); update(); }]]);
    const m = metrics(ui, ['precision', 'recall', 'Fréchet distance']);
    const msg = mk('div', 'c11f-msg'); ui.panel.append(msg);
    function update() { gen = L.genSet(base, modes, spread, junk); res = L.evaluate(real, realR, gen); draw(); }
    function draw() {
      if (!res) return;
      m[0].textContent = res.precision.toFixed(2); m[1].textContent = res.recall.toFixed(2); m[2].textContent = res.fd.total.toFixed(2);
      const p = res.precision, r = res.recall;
      msg.innerHTML = p >= 0.8 && r >= 0.8 ? '<b>Realistic and complete.</b> Almost every generated point lies on the real data, and almost every real point has a generated neighbor. The Fréchet distance is small.'
        : p >= 0.8 ? '<b>Realistic but incomplete: mode dropping.</b> The samples look right (high precision) but whole clusters are missing (low recall). A single number such as FID cannot tell you which of the two went wrong.'
        : r >= 0.8 ? '<b>Complete but unrealistic.</b> The samples cover all the data (high recall) but many land where no real data is (low precision): blurry or noisy outputs.'
        : '<b>Both are poor.</b> Samples miss parts of the data and also wander off it. The Fréchet distance rises; precision and recall show that both failures are present.';
      if (!cv.offsetParent && cv.width) return;
      const { ctx: c, w, h } = G().fit(cv, 1.45);
      c.clearRect(0, 0, w, h);
      const sc = Math.min((w - 16) / 6.8, (h - 16) / 4.8);
      const X = v => w / 2 + v * sc, Y = v => h / 2 - v * sc;
      c.fillStyle = css('--sunk'); c.fillRect(0, 0, w, h);
      const blue = css('--p-blue'), orange = css('--p-orange');
      if (balls) {
        c.fillStyle = css('--p-blue-soft'); c.globalAlpha = 0.6;
        real.forEach((q, i) => { c.beginPath(); c.arc(X(q[0]), Y(q[1]), realR[i] * sc, 0, 7); c.fill(); });
        c.globalAlpha = 1;
      }
      c.fillStyle = blue; c.globalAlpha = 0.75;
      real.forEach(q => { c.beginPath(); c.arc(X(q[0]), Y(q[1]), 2.6, 0, 7); c.fill(); });
      c.globalAlpha = 1;
      gen.forEach((q, i) => {
        c.beginPath(); c.arc(X(q[0]), Y(q[1]), 3.3, 0, 7);
        if (res.inReal[i]) { c.fillStyle = orange; c.fill(); }
        else { c.fillStyle = css('--surface'); c.fill(); c.strokeStyle = orange; c.lineWidth = 1.8; c.stroke(); }
      });
    }
    update();
    return { redraw: draw, onSlide: draw, destroy() {} };
  };

  /* ================= c11fid ================= */
  W.c11fid = function (el) {
    const L = W.c11flib;
    let shift = 1, k = 1, ang = 0;
    const ui = shell(el, 'fid', 'Fréchet distance between two Gaussians', 'blue: real · orange: generated');
    const cv = canvas('Two ellipses: the real Gaussian in blue and the generated Gaussian in orange, with a bar below that splits the Fréchet distance into its mean term and its shape term.');
    ui.vis.append(cv);
    legend(ui.vis, [['--p-blue', 'real features'], ['--p-orange', 'generated features'], ['--p-purple', 'mean term'], ['--p-teal', 'shape term']]);
    const s1 = slider(ui, 'sh', 'shift of the mean', { min: 0, max: 2.5, step: 0.05, value: shift, fmt: v => v.toFixed(2) }, v => { shift = v; draw(); });
    const s2 = slider(ui, 'k', 'width (× real width)', { min: 0.3, max: 2.5, step: 0.05, value: k, fmt: v => v.toFixed(2) }, v => { k = v; draw(); });
    const s3 = slider(ui, 'a', 'rotation', { min: 0, max: 90, step: 1, value: ang, fmt: v => v + '°' }, v => { ang = v; draw(); });
    const set = (a, b, c) => { shift = a; k = b; ang = c; s1.set(a); s2.set(b); s3.set(c); draw(); };
    buttons(ui, [['Only shifted', false, () => set(1, 1, 0)], ['Only too narrow', false, () => set(0, 0.5, 0)], ['Only rotated', false, () => set(0, 1, 90)]]);
    const m = metrics(ui, ['mean term', 'shape term', 'Fréchet distance']);
    const msg = mk('div', 'c11f-msg'); ui.panel.append(msg);
    // the kk-sigma ellipse of N((mx, 0), S); canvas y points down, so the angle is negated
    function ell(c, X, Y, sc, mx, S, kk) {
      const a = S[0][0], b = S[0][1], d = S[1][1], tr = a + d, det = a * d - b * b;
      const q = Math.sqrt(Math.max(tr * tr / 4 - det, 0)), l1 = tr / 2 + q, l2 = Math.max(tr / 2 - q, 0);
      const th = Math.abs(b) < 1e-12 ? (a >= d ? 0 : Math.PI / 2) : Math.atan2(l1 - a, b);
      c.beginPath(); c.ellipse(X(mx), Y(0), kk * Math.sqrt(l1) * sc, kk * Math.sqrt(l2) * sc, -th, 0, 2 * Math.PI);
    }
    function draw() {
      const S2 = L.genCov(k, ang), r = L.frechet2([0, 0], L.REAL_S, [shift, 0], S2);
      m[0].textContent = r.mean.toFixed(2); m[1].textContent = r.shape.toFixed(2); m[2].textContent = r.total.toFixed(2);
      msg.innerHTML = r.total < 0.02 ? '<b>Identical.</b> Same mean, same shape: the distance is zero.'
        : r.shape < 0.02 ? '<b>Only the mean differs.</b> The whole distance is the squared gap between the two centers.'
        : r.mean < 0.02 ? '<b>Only the shape differs.</b> Same center, but a different spread or orientation: generated features that are too alike (narrow) or too varied (wide).'
        : '<b>Both differ.</b> FID adds the two terms into one number, so the number alone does not say which went wrong.';
      if (!cv.offsetParent && cv.width) return;
      const { ctx: c, w, h } = G().fit(cv, 1.5);
      c.clearRect(0, 0, w, h);
      const plotH = h - 46, sc = Math.min(w / 8.4, plotH / 5.2), cx = w * 0.36;
      const X = v => cx + v * sc, Y = v => plotH / 2 - v * sc;
      c.fillStyle = css('--sunk'); c.fillRect(0, 0, w, plotH);
      c.save(); c.beginPath(); c.rect(0, 0, w, plotH); c.clip();
      c.strokeStyle = css('--line'); c.lineWidth = 1;
      c.beginPath(); c.moveTo(0, Y(0)); c.lineTo(w, Y(0)); c.moveTo(X(0), 0); c.lineTo(X(0), plotH); c.stroke();
      [[0, L.REAL_S, '--p-blue'], [shift, S2, '--p-orange']].forEach(([mx, S, tok]) => {
        const col = css(tok);
        c.fillStyle = css(tok + '-soft'); c.globalAlpha = 0.7; ell(c, X, Y, sc, mx, S, 2); c.fill(); c.globalAlpha = 1;
        c.strokeStyle = col; c.lineWidth = 2.4; ell(c, X, Y, sc, mx, S, 2); c.stroke();
        c.lineWidth = 1.2; c.setLineDash([4, 4]); ell(c, X, Y, sc, mx, S, 1); c.stroke(); c.setLineDash([]);
        c.fillStyle = col; c.beginPath(); c.arc(X(mx), Y(0), 4.5, 0, 7); c.fill();
      });
      if (shift > 0.05) {
        c.strokeStyle = css('--p-purple'); c.lineWidth = 2.6;
        c.beginPath(); c.moveTo(X(0), Y(0) - 10); c.lineTo(X(shift), Y(0) - 10); c.stroke();
      }
      c.restore();
      // stacked bar: mean term + shape term, on a fixed scale from 0 to 10
      const by = plotH + 12, bh = 16, x0 = 10, x1 = w - 10, V = v => x0 + Math.min(v, 10) / 10 * (x1 - x0);
      c.fillStyle = css('--sunk'); c.fillRect(x0, by, x1 - x0, bh);
      c.fillStyle = css('--p-purple'); c.fillRect(x0, by, V(r.mean) - x0, bh);
      c.fillStyle = css('--p-teal'); c.fillRect(V(r.mean), by, V(r.mean + r.shape) - V(r.mean), bh);
      c.strokeStyle = css('--line'); c.lineWidth = 1; c.strokeRect(x0, by, x1 - x0, bh);
      c.fillStyle = css('--ink-2'); c.font = '11px ' + css('--ui'); c.textAlign = 'left';
      c.fillText('0', x0, by + bh + 13); c.textAlign = 'right'; c.fillText('10', x1, by + bh + 13);
      c.textAlign = 'center'; c.fillText('Fréchet distance = mean term + shape term', (x0 + x1) / 2, by + bh + 13);
    }
    draw();
    return { redraw: draw, onSlide: draw, destroy() {} };
  };
})();
