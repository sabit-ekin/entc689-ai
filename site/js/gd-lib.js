/* Shared gradient-descent toolkit used by the sample lecture designs.
   Linear regression y ≈ w·x + b fitted by (momentum) gradient descent on MSE.
   Everything is plain JS: no dependencies besides optional highlight.js. */
(function () {
  'use strict';

  // ---------- data (seeded, so every page shows the same points) ----------
  function mulberry32(a) {
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  const rnd = mulberry32(7);
  const gauss = () => {
    const u = 1 - rnd(), v = rnd();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  };
  const N = 40, X = [], Y = [];
  for (let i = 0; i < N; i++) {
    const x = 4 * rnd();
    X.push(x);
    Y.push(1.5 * x + 0.8 + 0.5 * gauss());
  }
  const mean = a => a.reduce((s, v) => s + v, 0) / a.length;
  const Sx = mean(X), Sy = mean(Y);
  const Sxx = mean(X.map(v => v * v));
  const Sxy = mean(X.map((v, i) => v * Y[i]));
  const Syy = mean(Y.map(v => v * v));

  // L(w,b) = mean((w x + b - y)^2), expanded so it is O(1) to evaluate
  const loss = (w, b) =>
    w * w * Sxx + 2 * w * b * Sx + b * b - 2 * w * Sxy - 2 * b * Sy + Syy;
  const grad = (w, b) => [
    2 * (w * Sxx + b * Sx - Sxy),
    2 * (w * Sx + b - Sy)
  ];
  // Hessian = 2 [[Sxx, Sx], [Sx, 1]]
  const h11 = 2 * Sxx, h12 = 2 * Sx, h22 = 2;
  const tr = h11 + h22, det = h11 * h22 - h12 * h12;
  const lmax = tr / 2 + Math.sqrt(tr * tr / 4 - det);
  const lmin = tr / 2 - Math.sqrt(tr * tr / 4 - det);
  const wStar = (Sxy - Sx * Sy) / (Sxx - Sx * Sx);
  const bStar = Sy - wStar * Sx;
  const Lmin = loss(wStar, bStar);

  function run(o) {
    let w = o.w0, b = o.b0, vw = 0, vb = 0;
    const beta = o.beta || 0, path = [{ w, b, L: loss(w, b) }];
    for (let t = 0; t < o.steps; t++) {
      const g = grad(w, b);
      vw = beta * vw + g[0];
      vb = beta * vb + g[1];
      w -= o.eta * vw; b -= o.eta * vb;
      const L = loss(w, b);
      path.push({ w, b, L });
      if (!isFinite(L) || Math.abs(w) > 1e6) break;
    }
    return path;
  }

  // ---------- theme helpers ----------
  const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  function rgb(c) {
    c = c.trim();
    if (c[0] === '#') {
      if (c.length === 4) c = '#' + [...c.slice(1)].map(ch => ch + ch).join('');
      const n = parseInt(c.slice(1, 7), 16);
      return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
    }
    const m = c.match(/[\d.]+/g);
    return m ? m.slice(0, 3).map(Number) : [128, 128, 128];
  }
  // calls cb when the color theme may have changed; returns a function that removes both subscriptions
  // (call it from a widget's destroy(), so removed widgets are not kept alive)
  function onTheme(cb) {
    const mq = matchMedia('(prefers-color-scheme: dark)');
    mq.addEventListener ? mq.addEventListener('change', cb) : mq.addListener(cb);
    const mo = new MutationObserver(cb);
    mo.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme', 'class'] });
    return () => { mq.removeEventListener ? mq.removeEventListener('change', cb) : mq.removeListener(cb); mo.disconnect(); };
  }
  // while the page is being printed nothing starts to animate (widgets keep their complete state)
  const reducedMotion = () => document.documentElement.classList.contains('printing') || matchMedia('(prefers-reduced-motion: reduce)').matches;

  // ---------- canvas helpers ----------
  function fit(canvas, aspect) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(10, canvas.clientWidth);
    const h = aspect ? Math.round(w / aspect) : Math.max(10, canvas.clientHeight);
    if (aspect) canvas.style.height = h + 'px';
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h, dpr };
  }

  const VIEW = { w0: -1, w1: 4, b0: -3, b1: 4.5 };
  function mapper(view, w, h, pad) {
    pad = pad || 0;
    const sx = (w - 2 * pad) / (view.w1 - view.w0), sy = (h - 2 * pad) / (view.b1 - view.b0);
    return {
      x: p => pad + (p - view.w0) * sx,
      y: p => h - pad - (p - view.b0) * sy,
      inv: (px, py) => [view.w0 + (px - pad) / sx, view.b0 + (h - pad - py) / sy]
    };
  }

  // Filled log-spaced contour bands with iso-lines, cached per size+palette.
  const cache = new Map();
  function contour(ctx, w, h, dpr, opts) {
    const view = opts.view || VIEW;
    const lo = rgb(opts.low), hi = rgb(opts.high), ln = rgb(opts.line);
    const key = [w, h, dpr, opts.low, opts.high, opts.line, view.w0, view.w1, view.b0, view.b1].join('|');
    let img = cache.get(key);
    if (!img) {
      const W = Math.round(w * dpr), H = Math.round(h * dpr);
      const off = document.createElement('canvas'); off.width = W; off.height = H;
      const octx = off.getContext('2d');
      const id = octx.createImageData(W, H), d = id.data;
      const bands = 14, Lmax = Math.log(loss(view.w1, view.b1) - Lmin + 0.05), L0 = Math.log(0.02);
      const band = new Int16Array(W * H);
      for (let j = 0; j < H; j++) {
        const bb = view.b1 - (j / H) * (view.b1 - view.b0);
        for (let i = 0; i < W; i++) {
          const ww = view.w0 + (i / W) * (view.w1 - view.w0);
          const t = (Math.log(loss(ww, bb) - Lmin + 0.02) - L0) / (Lmax - L0);
          band[j * W + i] = Math.max(0, Math.min(bands - 1, Math.floor(t * bands)));
        }
      }
      for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) {
        const k = j * W + i, b0 = band[k];
        const edge = (i < W - 1 && band[k + 1] !== b0) || (j < H - 1 && band[k + W] !== b0);
        const f = Math.pow(b0 / (bands - 1), 0.85);
        let r = lo[0] + (hi[0] - lo[0]) * f, g = lo[1] + (hi[1] - lo[1]) * f, b = lo[2] + (hi[2] - lo[2]) * f;
        if (edge) { r = r * 0.45 + ln[0] * 0.55; g = g * 0.45 + ln[1] * 0.55; b = b * 0.45 + ln[2] * 0.55; }
        d[4 * k] = r; d[4 * k + 1] = g; d[4 * k + 2] = b; d[4 * k + 3] = 255;
      }
      octx.putImageData(id, 0, 0);
      img = off;
      if (cache.size > 12) cache.clear();
      cache.set(key, img);
    }
    ctx.save(); ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.drawImage(img, 0, 0); ctx.restore();
  }

  function drawPath(ctx, m, path, upto, color, opts) {
    opts = opts || {};
    const n = Math.min(path.length, upto == null ? path.length : upto + 1);
    ctx.save();
    ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = opts.width || 2;
    ctx.lineJoin = 'round';
    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const X = m.x(path[i].w), Y = m.y(path[i].b);
      i ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y);
    }
    ctx.stroke();
    for (let i = 0; i < n; i++) {
      ctx.beginPath();
      ctx.arc(m.x(path[i].w), m.y(path[i].b), i === n - 1 ? 5 : 2.4, 0, 7);
      ctx.fill();
    }
    if (opts.ring !== false && n) {
      ctx.strokeStyle = opts.ringColor || color; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(m.x(path[n - 1].w), m.y(path[n - 1].b), 9, 0, 7); ctx.stroke();
    }
    ctx.restore();
  }

  function drawStar(ctx, m, color) {
    const x = m.x(wStar), y = m.y(bStar);
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(x - 6, y - 6); ctx.lineTo(x + 6, y + 6); ctx.moveTo(x + 6, y - 6); ctx.lineTo(x - 6, y + 6); ctx.stroke();
    ctx.restore();
  }

  // scatter + current fitted line
  function drawFit(ctx, w, h, wb, c) {
    const pad = 28, xm = v => pad + (v / 4.2) * (w - pad * 1.5), ym = v => h - pad - ((v + 1) / 9) * (h - pad * 1.6);
    ctx.save();
    ctx.strokeStyle = c.grid; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(pad, h - pad); ctx.lineTo(w - 6, h - pad); ctx.moveTo(pad, h - pad); ctx.lineTo(pad, 8); ctx.stroke();
    ctx.fillStyle = c.text; ctx.font = '11px ' + (c.font || 'sans-serif');
    ctx.fillText('x', w - 14, h - pad + 14); ctx.fillText('y', pad - 14, 16);
    ctx.fillStyle = c.point;
    for (let i = 0; i < N; i++) { ctx.beginPath(); ctx.arc(xm(X[i]), ym(Y[i]), 3, 0, 7); ctx.fill(); }
    if (wb) {
      ctx.strokeStyle = c.line; ctx.lineWidth = 2.5;
      ctx.beginPath(); ctx.moveTo(xm(0), ym(wb.b)); ctx.lineTo(xm(4.2), ym(wb.w * 4.2 + wb.b)); ctx.stroke();
    }
    ctx.restore();
  }

  // loss vs iteration, log scale
  function drawLossCurve(ctx, w, h, series, c, upto) {
    const pad = { l: 40, r: 10, t: 10, b: 24 };
    const all = series.flatMap(s => s.path.map(p => p.L)).filter(isFinite);
    const lo = Math.log10(Math.max(1e-3, Lmin * 0.9)), hi = Math.log10(Math.min(1e4, Math.max(...all, 1)));
    const maxN = Math.max(...series.map(s => s.path.length)) - 1 || 1;
    const xm = i => pad.l + (i / maxN) * (w - pad.l - pad.r);
    const ym = L => { const v = Math.log10(Math.max(1e-3, Math.min(1e4, L))); return pad.t + (1 - (v - lo) / (hi - lo || 1)) * (h - pad.t - pad.b); };
    ctx.save();
    ctx.font = '10px ' + (c.font || 'sans-serif'); ctx.fillStyle = c.text; ctx.strokeStyle = c.grid; ctx.lineWidth = 1;
    for (let e = Math.ceil(lo); e <= Math.floor(hi); e++) {
      const y = ym(Math.pow(10, e));
      ctx.globalAlpha = 0.6; ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke(); ctx.globalAlpha = 1;
      ctx.fillText(e === 0 ? '1' : '1e' + e, 4, y + 3);
    }
    ctx.fillText('iteration', w - pad.r - 46, h - 6);
    ctx.fillText('0', pad.l - 3, h - 6);
    ctx.fillText(String(maxN), w - pad.r - 60, h - 6);
    series.forEach(s => {
      ctx.strokeStyle = s.color; ctx.lineWidth = 2; ctx.beginPath();
      const n = upto == null ? s.path.length : Math.min(s.path.length, upto + 1);
      for (let i = 0; i < n; i++) { const p = s.path[i]; i ? ctx.lineTo(xm(i), ym(p.L)) : ctx.moveTo(xm(i), ym(p.L)); }
      ctx.stroke();
    });
    ctx.restore();
  }

  // ---------- code templates ----------
  const fmt = v => (Math.round(v * 1000) / 1000).toString();
  const code = {
    python: p => `import numpy as np

# synthetic data: y ≈ 1.5x + 0.8 plus noise
rng = np.random.default_rng(7)
x = rng.uniform(0, 4, 40)
y = 1.5 * x + 0.8 + rng.normal(0, 0.5, 40)

def loss(w, b):
    return np.mean((w * x + b - y) ** 2)

def grad(w, b):
    r = w * x + b - y                  # residuals
    return 2 * np.mean(r * x), 2 * np.mean(r)

w, b = ${fmt(p.w0)}, ${fmt(p.b0)}                  # starting point
eta, beta = ${fmt(p.eta)}, ${fmt(p.beta || 0)}             # learning rate, momentum
vw = vb = 0.0
for t in range(${p.steps}):
    gw, gb = grad(w, b)
    vw = beta * vw + gw
    vb = beta * vb + gb
    w, b = w - eta * vw, b - eta * vb
    if t % 10 == 0:
        print(f"step {t:3d}  loss = {loss(w, b):.4f}")`,
    matlab: p => `% synthetic data: y ≈ 1.5x + 0.8 plus noise
rng(7);
x = 4 * rand(40, 1);
y = 1.5 * x + 0.8 + 0.5 * randn(40, 1);

loss = @(w, b) mean((w * x + b - y).^2);

w = ${fmt(p.w0)};  b = ${fmt(p.b0)};            % starting point
eta = ${fmt(p.eta)};  beta = ${fmt(p.beta || 0)};      % learning rate, momentum
vw = 0;  vb = 0;
for t = 1:${p.steps}
    r  = w * x + b - y;           % residuals
    gw = 2 * mean(r .* x);
    gb = 2 * mean(r);
    vw = beta * vw + gw;
    vb = beta * vb + gb;
    w  = w - eta * vw;
    b  = b - eta * vb;
    if mod(t, 10) == 1
        fprintf('step %3d  loss = %.4f\\n', t, loss(w, b));
    end
end`
  };

  /* Build a tabbed code panel inside `root`.
     root must contain: buttons [data-lang], a <pre><code>, and optional [data-copy] button. */
  function codeTabs(root, getParams) {
    let lang = 'python';
    const codeEl = root.querySelector('code');
    const tabs = [...root.querySelectorAll('[data-lang]')];
    function render() {
      codeEl.className = 'language-' + lang;
      codeEl.textContent = code[lang](getParams());
      delete codeEl.dataset.highlighted;
      if (window.hljs) { try { window.hljs.highlightElement(codeEl); } catch (e) { /* plain text fallback */ } }
      tabs.forEach(t => t.setAttribute('aria-selected', String(t.dataset.lang === lang)));
    }
    tabs.forEach(t => t.addEventListener('click', () => { lang = t.dataset.lang; render(); }));
    const copy = root.querySelector('[data-copy]');
    if (copy) copy.addEventListener('click', () => {
      const txt = codeEl.textContent, label = copy.textContent;
      const done = msg => { copy.textContent = msg; setTimeout(() => (copy.textContent = label), 1400); };
      const fallback = () => {
        const r = document.createRange(); r.selectNodeContents(codeEl);
        const s = getSelection(); s.removeAllRanges(); s.addRange(r); done('Selected');
      };
      try {
        navigator.clipboard.writeText(txt).then(() => done('Copied'), fallback);
      } catch (e) { fallback(); }
    });
    render();
    return render;
  }

  window.GD = {
    data: { x: X, y: Y }, loss, grad, run, lmax, lmin, wStar, bStar, Lmin, etaMax: 2 / lmax,
    css, rgb, onTheme, reducedMotion, fit, VIEW, mapper, contour, drawPath, drawStar, drawFit, drawLossCurve,
    code, codeTabs, fmt
  };
})();
