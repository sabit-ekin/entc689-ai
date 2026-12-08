/* Lecture widgets for gradient descent (Lecture 4) and SGD (Lecture 5),
   plus generic teaching widgets: predict-then-reveal and a class poll.
   Contract: Widgets.NAME(el, ctx) -> { redraw(), onSlide?(unit), play?(), destroy?() } */
(function () {
  'use strict';
  const W = (window.Widgets = window.Widgets || {});
  const G = window.GD;
  const motion = () => !G.reducedMotion();
  const C = () => ({
    low: G.css('--c-low'), high: G.css('--c-high'), line: G.css('--c-line'),
    ink: G.css('--ink'), ink2: G.css('--ink-2'), rule: G.css('--line'), maroon: G.css('--maroon-ink'),
    blue: G.css('--ink-blue'), warn: G.css('--warn'), good: G.css('--good'), font: G.css('--ui')
  });
  const vis = p => p.filter(q => Math.abs(q.w) < 50 && Math.abs(q.b) < 50);
  let uid = 0;
  const h = (html) => { const t = document.createElement('template'); t.innerHTML = html.trim(); return t.content.firstChild; };

  /* ---------------- story: scrolly in notes, fragment-stepped in slides ---------------- */
  W.gdstory = function (el) {
    const START = { w0: -0.5, b0: 4 };
    const SC = {
      start: { path: [{ w: START.w0, b: START.b0, L: G.loss(START.w0, START.b0) }] },
      good: { eta: 0.1, beta: 0, steps: 60 }, small: { eta: 0.02, beta: 0, steps: 100 },
      big: { eta: 0.16, beta: 0, steps: 60 }, mom: { eta: 0.05, beta: 0.8, steps: 60 }
    };
    Object.values(SC).forEach(s => { if (!s.path) s.path = G.run(Object.assign({}, START, s)); });
    const steps = [...el.querySelectorAll('.step')];
    // in slides the story sits in the shared interactive frame with an Explainer title (hidden in the notes)
    if (!el.querySelector(':scope > .bench-h')) {
      const head = h('<div class="bench-h"><b></b></div>');
      head.querySelector('b').textContent = el.dataset.title || 'Explainer · Gradient descent, step by step';
      el.insertBefore(head, el.firstChild);
    }
    const fig = h('<div class="fig"><canvas aria-label="Loss contour map with the optimizer path for the current step"></canvas><div class="info" aria-live="polite"></div></div>');
    el.appendChild(fig);
    const cv = fig.querySelector('canvas'), info = fig.querySelector('.info');
    let scene = 'start', n = 0, raf = 0;
    function draw() {
      if (!cv.offsetParent) return;
      // slides: at most 19em tall, done by limiting the width (the drawing keeps its 1.3 aspect, nothing is squashed)
      const slide = document.documentElement.classList.contains('slides');
      cv.style.maxWidth = slide ? (19 * 1.3 * (parseFloat(getComputedStyle(cv).fontSize) || 16)).toFixed(1) + 'px' : '';
      const { ctx, w, h: H, dpr } = G.fit(cv, 1.3), c = C(), m = G.mapper(G.VIEW, w, H);
      G.contour(ctx, w, H, dpr, c); G.drawStar(ctx, m, c.ink);
      const s = SC[scene], p = vis(s.path);
      G.drawPath(ctx, m, p, n, scene === 'big' ? c.warn : c.maroon, { width: 2.4 });
      if (scene === 'start') {
        const g = G.grad(START.w0, START.b0), len = Math.hypot(g[0], g[1]);
        const x = m.x(START.w0), y = m.y(START.b0), dx = -g[0] / len * 55, dy = g[1] / len * 55;
        ctx.strokeStyle = c.blue; ctx.lineWidth = 2.6; ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x + dx, y + dy); ctx.stroke();
        ctx.fillStyle = c.blue; ctx.font = '700 13px ' + c.font; ctx.fillText('−∇L', x + dx + 6, y + dy + 4);
      }
      const q = p[Math.min(n, p.length - 1)];
      info.textContent = s.eta ? `η = ${s.eta}${s.beta ? ', β = ' + s.beta : ''} · iteration ${Math.min(n, p.length - 1)} · L = ${q.L.toFixed(3)}` : 'iteration 0';
    }
    function play(k) {
      if (k === scene && raf) return;
      scene = k; cancelAnimationFrame(raf); raf = 0;
      const N = SC[k].path.length - 1;
      if (!motion() || !N) { n = N; return draw(); }
      n = 0; let last = 0;
      const tick = t => { if (t - last > 35) { n++; last = t; draw(); } raf = n < N && cv.offsetParent ? requestAnimationFrame(tick) : 0; if (!raf) { n = N; } };
      draw(); raf = requestAnimationFrame(tick);
    }
    const io = new IntersectionObserver(es => es.forEach(e => {
      if (document.documentElement.classList.contains('slides') || !e.isIntersecting) return;
      steps.forEach(s => s.classList.toggle('cur', s === e.target));
      if (e.target.dataset.k !== scene) play(e.target.dataset.k);
    }), { rootMargin: '-45% 0px -45% 0px' });
    steps.forEach(s => io.observe(s));
    if (steps[0]) steps[0].classList.add('cur');
    return {
      redraw: draw,
      onSlide() {
        const shown = steps.filter(s => s.classList.contains('shown'));
        const last = shown[shown.length - 1];
        steps.forEach(s => s.classList.toggle('cur', s === last));
        play(last ? last.dataset.k : 'start');
      },
      autoFirst: true,
      destroy() { io.disconnect(); cancelAnimationFrame(raf); }
    };
  };

  /* ---------------- small multiples for three learning rates ---------------- */
  W.gdmult = function (el) {
    const etas = (el.dataset.etas || '0.02,0.1,0.16').split(',').map(Number);
    const labels = ['too slow', 'good', 'diverges'], colors = ['--warn', '--good', '--maroon-ink'];
    el.classList.add('mult');
    el.innerHTML = etas.map((e, k) => `<figure><canvas aria-label="Gradient descent path with learning rate ${e}"></canvas><figcaption style="color:var(${colors[k]})">η = ${e} · ${labels[k]}</figcaption></figure>`).join('');
    const paths = etas.map(eta => vis(G.run({ w0: -0.5, b0: 4, eta, steps: 80 })));
    const cvs = [...el.querySelectorAll('canvas')];
    let i = 80, t = 0, seen = false;
    function draw() {
      const c = C();
      cvs.forEach((cv, k) => {
        if (!cv.offsetParent) return;
        const A = G.fit(cv, 1.2), m = G.mapper(G.VIEW, A.w, A.h);
        G.contour(A.ctx, A.w, A.h, A.dpr, c); G.drawStar(A.ctx, m, c.ink);
        G.drawPath(A.ctx, m, paths[k], i, G.css(colors[k]), { width: 2.2 });
      });
    }
    function play() {
      clearInterval(t);
      if (!motion()) { i = 80; return draw(); }
      i = 0; t = setInterval(() => { i++; draw(); if (i >= 80 || !el.offsetParent) clearInterval(t); }, 45);
    }
    const io = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting && !seen && !el.closest('.reveal-target:not(.revealed)')) { seen = true; play(); } }), { threshold: 0.4 });
    io.observe(el);
    return { redraw: draw, play, onSlide: play, destroy() { clearInterval(t); io.disconnect(); } };
  };

  /* ---------------- workbench: momentum GD with synced readouts ---------------- */
  // The loss map is a little flatter in slide view so the whole simulation fits a 16:9 slide.
  const mapAspect = () => (document.documentElement.classList.contains('slides') ? 1.5 : 1.25);
  W.gdbench = function (el) {
    const id = 'gb' + (++uid);
    el.innerHTML = `
      <div class="bench-h"><b>${el.dataset.title || 'Momentum gradient descent'}</b><span class="stable"></span></div>
      <div class="bench-b">
        <div><canvas class="map" style="cursor:crosshair" aria-label="Loss contour; click to set the start point"></canvas></div>
        <div class="panel">
          <div><div class="mini">Current fit</div><canvas class="fitc" aria-label="Data and current fitted line"></canvas></div>
          <div class="ctl"><div class="r"><label for="${id}e">Learning rate η</label><output></output></div><input id="${id}e" type="range" min="0.005" max="0.2" step="0.005" value="0.05"></div>
          <div class="ctl"><div class="r"><label for="${id}b">Momentum β</label><output></output></div><input id="${id}b" type="range" min="0" max="0.95" step="0.05" value="0.8"></div>
          <div class="btns"><button class="btn primary" data-a="play">Play</button><button class="btn" data-a="step">Step</button><button class="btn" data-a="reset">Reset</button></div>
          <div class="metrics"><div><span>Iteration</span><b class="it">0</b></div><div><span>Loss</span><b class="ls">–</b></div><div><span>|∇L|</span><b class="gn">–</b></div></div>
          <div class="liveeq"></div>
          <div class="notes-only"><div class="mini">Loss vs. iteration (log scale)</div><canvas class="lossc" aria-label="Loss versus iteration"></canvas></div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s);
    const eta = $('#' + id + 'e'), beta = $('#' + id + 'b'), outs = el.querySelectorAll('.ctl output');
    const B = { w0: -0.5, b0: 4, path: [], i: 0, timer: 0 };
    const P = () => ({ w0: B.w0, b0: B.b0, eta: +eta.value, beta: +beta.value, steps: 80 });
    const rec = () => { B.path = G.run(P()); };
    function draw() {
      outs[0].textContent = (+eta.value).toFixed(3); outs[1].textContent = (+beta.value).toFixed(2);
      if (!$('.map').offsetParent) return;
      const c = C(), A = G.fit($('.map'), mapAspect()), m = G.mapper(G.VIEW, A.w, A.h);
      G.contour(A.ctx, A.w, A.h, A.dpr, c); G.drawStar(A.ctx, m, c.ink);
      G.drawPath(A.ctx, m, vis(B.path), B.i, c.maroon, { width: 2.4 });
      A.ctx.fillStyle = c.ink2; A.ctx.font = '11px ' + c.font;
      A.ctx.fillText('w (slope) →', A.w - 80, A.h - 8); A.ctx.fillText('↑ b (intercept)', 8, 16);
      const p = B.path[Math.min(B.i, B.path.length - 1)];
      const F = G.fit($('.fitc'), document.documentElement.classList.contains('slides') ? 2.6 : 1.9);
      G.drawFit(F.ctx, F.w, F.h, p, { grid: c.rule, text: c.ink2, point: c.ink2, line: c.maroon, font: c.font });
      if ($('.lossc').offsetParent) { const L = G.fit($('.lossc'), 2.6); G.drawLossCurve(L.ctx, L.w, L.h, [{ path: B.path, color: c.maroon }], { grid: c.rule, text: c.ink2, font: c.font }, B.i); }
      const g = G.grad(p.w, p.b), e = +eta.value, bt = +beta.value, r = e * G.lmax;
      $('.it').textContent = Math.min(B.i, B.path.length - 1);
      $('.ls').textContent = isFinite(p.L) ? p.L.toFixed(4) : '∞';
      $('.gn').textContent = isFinite(g[0]) ? Math.hypot(g[0], g[1]).toFixed(3) : '∞';
      $('.liveeq').innerHTML = `v<sub>t+1</sub> = <b>${bt.toFixed(2)}</b>·v<sub>t</sub> + ∇L(θ<sub>t</sub>)<br>θ<sub>t+1</sub> = θ<sub>t</sub> − <b>${e.toFixed(3)}</b>·v<sub>t+1</sub>`;
      const st = $('.stable');
      st.className = 'stable ' + (bt > 0 || r < 2 ? 'ok' : 'bad');
      st.textContent = bt > 0 ? `η·λmax = ${r.toFixed(2)} · momentum on` : r < 2 ? `η·λmax = ${r.toFixed(2)} < 2 · stable` : `η·λmax = ${r.toFixed(2)} ≥ 2 · diverges`;
    }
    const stop = () => { clearInterval(B.timer); B.timer = 0; $('[data-a=play]').textContent = 'Play'; };
    function play() {
      if (B.timer) return stop();
      if (B.i >= B.path.length - 1) B.i = 0;
      if (!motion()) { B.i = B.path.length - 1; return draw(); }
      $('[data-a=play]').textContent = 'Pause';
      B.timer = setInterval(() => { B.i++; draw(); if (B.i >= B.path.length - 1 || !el.offsetParent) stop(); }, 40);
    }
    [eta, beta].forEach(inp => inp.addEventListener('input', () => { stop(); rec(); B.i = B.path.length - 1; draw(); }));
    $('[data-a=play]').onclick = play;
    $('[data-a=step]').onclick = () => { stop(); B.i = Math.min(B.i + 1, B.path.length - 1); draw(); };
    $('[data-a=reset]').onclick = () => { stop(); B.i = 0; draw(); };
    $('.map').addEventListener('click', e => {
      if (window.Ink && Ink.tool) return;
      const r = $('.map').getBoundingClientRect(), m = G.mapper(G.VIEW, r.width, r.height);
      [B.w0, B.b0] = m.inv(e.clientX - r.left, e.clientY - r.top);
      stop(); rec(); B.i = 0; play();
    });
    rec(); B.i = B.path.length - 1;
    return { redraw: draw, onSlide: draw, destroy: stop };
  };

  /* ---------------- SGD bench: mini-batch noise and learning-rate decay ---------------- */
  function mulberry(a) { return function () { a |= 0; a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
  function runSGD(o) {
    const X = G.data.x, Y = G.data.y, n = X.length, rnd = mulberry(o.seed || 1);
    let w = o.w0, b = o.b0;
    const path = [{ w, b, L: G.loss(w, b) }];
    let idx = [...Array(n).keys()], pos = n;
    for (let t = 0; t < o.steps; t++) {
      let gw = 0, gb = 0;
      for (let k = 0; k < o.batch; k++) {
        if (pos >= n) { for (let i = n - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [idx[i], idx[j]] = [idx[j], idx[i]]; } pos = 0; }
        const i = idx[pos++], r = w * X[i] + b - Y[i];
        gw += 2 * r * X[i]; gb += 2 * r;
      }
      const lr = o.decay ? o.eta / (1 + t / 25) : o.eta;
      w -= lr * gw / o.batch; b -= lr * gb / o.batch;
      path.push({ w, b, L: G.loss(w, b) });
      if (!isFinite(w) || Math.abs(w) > 1e6) break;
    }
    return path;
  }
  W.sgd = function (el) {
    const id = 'sg' + (++uid), SIZES = [1, 2, 4, 8, 20, 40];
    el.innerHTML = `
      <div class="bench-h"><b>${el.dataset.title || 'Mini-batch SGD'}</b><span class="stable ok"></span></div>
      <div class="bench-b">
        <div><canvas class="map" aria-label="Loss contour with the SGD path"></canvas></div>
        <div class="panel">
          <div class="ctl"><div class="r"><label for="${id}s">Batch size</label><output></output></div><input id="${id}s" type="range" min="0" max="5" step="1" value="1"></div>
          <div class="ctl"><div class="r"><label for="${id}e">Learning rate η</label><output></output></div><input id="${id}e" type="range" min="0.005" max="0.12" step="0.005" value="0.05"></div>
          <label class="chk"><input type="checkbox" class="decay"> Decay η<sub>t</sub> = η / (1 + t/25)</label>
          <label class="chk"><input type="checkbox" class="ghost" checked> Show full-batch path</label>
          <div class="btns"><button class="btn primary" data-a="play">Play</button><button class="btn" data-a="seed">New random batches</button></div>
          <div class="metrics"><div><span>Step</span><b class="it">0</b></div><div><span>Epoch</span><b class="ep">0</b></div><div><span>Loss</span><b class="ls">–</b></div></div>
          <div><div class="mini">Full-data loss per step (log scale)</div><canvas class="lossc" aria-label="Loss versus step"></canvas></div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s);
    const S = { seed: 3, path: [], full: [], i: 0, timer: 0 };
    const opts = () => ({ w0: -0.5, b0: 4, eta: +$('#' + id + 'e').value, batch: SIZES[+$('#' + id + 's').value], steps: 120, decay: $('.decay').checked, seed: S.seed });
    const rec = () => { const o = opts(); S.path = runSGD(o); S.full = G.run({ w0: -0.5, b0: 4, eta: o.eta, steps: 120 }); };
    function draw() {
      const o = opts(), outs = el.querySelectorAll('.ctl output');
      outs[0].textContent = o.batch === 40 ? '40 (full batch)' : o.batch; outs[1].textContent = o.eta.toFixed(3);
      if (!$('.map').offsetParent) return;
      const c = C(), A = G.fit($('.map'), mapAspect()), m = G.mapper(G.VIEW, A.w, A.h);
      G.contour(A.ctx, A.w, A.h, A.dpr, c); G.drawStar(A.ctx, m, c.ink);
      if ($('.ghost').checked) { A.ctx.globalAlpha = 0.55; G.drawPath(A.ctx, m, vis(S.full), S.i, c.blue, { width: 1.6, ring: false }); A.ctx.globalAlpha = 1; }
      G.drawPath(A.ctx, m, vis(S.path), S.i, c.maroon, { width: 2 });
      const L = G.fit($('.lossc'), 2.4);
      const series = [{ path: S.path, color: c.maroon }];
      if ($('.ghost').checked) series.push({ path: S.full, color: c.blue });
      G.drawLossCurve(L.ctx, L.w, L.h, series, { grid: c.rule, text: c.ink2, font: c.font }, S.i);
      const p = S.path[Math.min(S.i, S.path.length - 1)];
      $('.it').textContent = Math.min(S.i, S.path.length - 1);
      $('.ep').textContent = (Math.min(S.i, S.path.length - 1) * o.batch / 40).toFixed(1);
      $('.ls').textContent = isFinite(p.L) ? p.L.toFixed(4) : '∞';
      $('.stable').textContent = `gradient cost per step: ${o.batch} of 40 points`;
    }
    const stop = () => { clearInterval(S.timer); S.timer = 0; $('[data-a=play]').textContent = 'Play'; };
    function play() {
      if (S.timer) return stop();
      if (S.i >= S.path.length - 1) S.i = 0;
      if (!motion()) { S.i = S.path.length - 1; return draw(); }
      $('[data-a=play]').textContent = 'Pause';
      S.timer = setInterval(() => { S.i++; draw(); if (S.i >= S.path.length - 1 || !el.offsetParent) stop(); }, 40);
    }
    el.querySelectorAll('input').forEach(inp => inp.addEventListener('input', () => { stop(); rec(); S.i = S.path.length - 1; draw(); }));
    $('[data-a=play]').onclick = play;
    $('[data-a=seed]').onclick = () => { stop(); S.seed++; rec(); S.i = 0; play(); };
    rec(); S.i = S.path.length - 1;
    return { redraw: draw, onSlide: draw, destroy: stop };
  };

  /* ---------------- predict, then reveal ----------------
     <div data-widget="predict" data-answer="2" data-why="..."> <p class="pq">Question</p> <ul><li>A</li>...</ul> </div>
     The next sibling with class .reveal-target (or one at the top of the next unit) stays blurred until the student answers. */
  W.predict = function (el, ctx) {
    const opts = [...el.querySelectorAll('li')].map(li => li.innerHTML);
    const ans = +el.dataset.answer, why = el.dataset.why || '';
    const q = el.querySelector('.pq');
    el.innerHTML = '';
    el.classList.add('predict');
    el.appendChild(h(`<div class="pk">${window.ActIcon ? window.ActIcon('pred') : ''}Predict first</div>`));
    if (q) el.appendChild(q);
    const box = h('<div class="opts"></div>');
    opts.forEach((o, k) => { const b = document.createElement('button'); b.innerHTML = o; b.dataset.k = k; box.appendChild(b); });
    el.appendChild(box);
    const fb = h('<div class="fb" aria-live="polite"></div>');
    el.appendChild(fb);
    let target = el.nextElementSibling;
    while (target && !target.classList.contains('reveal-target')) target = target.nextElementSibling;
    let nextSlide = false;     // the simulation may be the next unit's own slide
    if (!target) { const nu = el.closest('.unit') && el.closest('.unit').nextElementSibling; target = nu && nu.querySelector(':scope > .reveal-target'); nextSlide = !!target; }
    // A simulation on the next slide would look broken if the vote was skipped: offer to show it anyway (no layout shift).
    if (nextSlide && target && !(target.previousElementSibling && target.previousElementSibling.classList.contains('reveal-skip'))) {
      const sk = h('<div class="reveal-skip"><button type="button" class="btn">Answer the prediction on the previous slide, or show it now</button></div>');
      sk.querySelector('button').addEventListener('click', () => {
        target.classList.add('revealed'); sk.remove();
        const inst = ctx && ctx.instanceOf(target.matches('[data-widget]') ? target : target.querySelector('[data-widget]'));
        if (inst && inst.play) setTimeout(() => inst.play(), 250);
      });
      target.parentNode.insertBefore(sk, target);
    }
    box.querySelectorAll('button').forEach(b => b.addEventListener('click', () => {
      box.querySelectorAll('button').forEach(x => x.classList.add(+x.dataset.k === ans ? 'right' : (x === b ? 'wrong' : 'dim')));
      fb.innerHTML = (+b.dataset.k === ans ? 'You predicted correctly. ' : 'Not quite. ') + why + (target ? (nextSlide && document.documentElement.classList.contains('slides') ? ' Watch it on the next slide.' : ' Watch it below.') : '');
      if (target && !target.classList.contains('revealed')) {
        target.classList.add('revealed');
        const inst = ctx && ctx.instanceOf(target.matches('[data-widget]') ? target : target.querySelector('[data-widget]'));
        if (inst && inst.play) setTimeout(() => inst.play(), 250);
      }
      if (window.Progress) Progress.mark('predict', el.closest('.unit').dataset.id);
    }));
    return { redraw() {} };
  };

  /* ---------------- class poll ----------------
     Votes arrive from this window and from any "vote" window open on the same computer
     (BroadcastChannel). Phones need a shared server; see the guide. */
  W.poll = function (el) {
    const pid = el.dataset.poll || 'poll';
    const opts = [...el.querySelectorAll('li')].map(li => li.textContent.trim());
    const q = (el.querySelector('.pq') || {}).innerHTML || '';
    const ans = el.dataset.answer != null ? +el.dataset.answer : -1;
    const counts = opts.map(() => 0);
    el.classList.add('poll');
    el.innerHTML = `<div class="pk">${window.ActIcon ? window.ActIcon('poll') : ''}Class poll</div><div class="pq">${q}</div><div class="bars"></div>
      <div class="btns"><button class="btn" data-a="reveal">Reveal answer</button><button class="btn" data-a="reset">Reset votes</button><a class="btn" data-a="open" href="#vote-${pid}" target="_blank" rel="noopener">Open voting page</a></div>
      <div class="pnote">Click a bar to add a vote, or open the voting page in other windows. Votes from students' phones need a shared server (see the authoring guide).</div>`;
    const bars = el.querySelector('.bars');
    let revealed = false;
    // the bars are built once (MathJax typesets their labels with the rest of the section) and then only their
    // counts, widths, classes and labels for screen readers change, so math stays typeset and focus stays put
    const letter = k => String.fromCharCode(65 + k);
    const btns = opts.map((o, k) => {
      const b = document.createElement('button');
      b.type = 'button'; b.className = 'bar'; b.dataset.k = k;
      b.innerHTML = '<span class="lab"></span><span class="fill"></span><span class="n"></span><span class="pv-sr"></span>';
      b.querySelector('.lab').textContent = letter(k) + '. ' + o;
      b.addEventListener('click', () => { counts[k]++; draw(); });
      bars.appendChild(b);
      return b;
    });
    function draw() {
      const tot = counts.reduce((a, b) => a + b, 0) || 1;
      btns.forEach((b, k) => {
        const right = revealed && k === ans;
        b.classList.toggle('right', right);
        b.querySelector('.fill').style.width = (counts[k] / tot * 100).toFixed(1) + '%';
        b.querySelector('.n').textContent = counts[k];
        b.querySelector('.pv-sr').textContent = ` vote${counts[k] === 1 ? '' : 's'}${right ? ', the correct answer' : ''}`;   // read after the count, not shown
      });
    }
    let ch = null;
    try { ch = new BroadcastChannel('course-poll'); ch.onmessage = e => { if (e.data && e.data.poll === pid && counts[e.data.k] != null) { counts[e.data.k]++; draw(); } if (e.data && e.data.ask === pid) ch.postMessage({ info: pid, q, opts }); }; } catch (e) { /* not supported */ }
    el.querySelector('[data-a=reveal]').onclick = () => { revealed = true; draw(); };
    el.querySelector('[data-a=reset]').onclick = () => { counts.fill(0); revealed = false; draw(); };
    draw();
    return { redraw() {}, destroy() { if (ch) ch.close(); } };
  };
})();
