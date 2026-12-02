/* Chapter 13 simulations (section 13.2: vision-language, speech and audio models).
   c13bspec    spectrogram explorer: a signal, its waveform and its short-time Fourier transform; window length
               trades time detail for frequency detail; optional Mel frequency axis
   c13btokens  image-token budget: how many tokens one image becomes under three strategies
               (resize to a fixed square, tiles plus a thumbnail, native-resolution patches with a cap)
   c13bvoice   voice-agent latency: the cascade (speech-to-text, language model, text-to-speech) against
               an end-to-end speech model, stage by stage, with and without streaming (toy stage times)
   Contract: Widgets.NAME(el, ctx) -> { redraw(), onSlide?(), destroy?() }
   Pure logic lives in W.c13blib so it can be tested with node. */
(function () {
  'use strict';
  const root = typeof window !== 'undefined' ? window : globalThis;
  const W = (root.Widgets = root.Widgets || {});
  let uid = 0;

  /* ======================= pure logic ======================= */

  // In-place iterative radix-2 FFT. re, im: Float64Array of length n (a power of 2).
  function fft(re, im) {
    const n = re.length;
    for (let i = 1, j = 0; i < n; i++) {
      let bit = n >> 1;
      for (; j & bit; bit >>= 1) j ^= bit;
      j ^= bit;
      if (i < j) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; }
    }
    for (let len = 2; len <= n; len <<= 1) {
      const ang = -2 * Math.PI / len, wr = Math.cos(ang), wi = Math.sin(ang);
      for (let i = 0; i < n; i += len) {
        let cr = 1, ci = 0;
        for (let k = 0; k < len / 2; k++) {
          const a = i + k, b = a + len / 2;
          const xr = re[b] * cr - im[b] * ci, xi = re[b] * ci + im[b] * cr;
          re[b] = re[a] - xr; im[b] = im[a] - xi; re[a] += xr; im[a] += xi;
          const t = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = t;
        }
      }
    }
  }
  const hann = n => Float64Array.from({ length: n }, (_, i) => 0.5 - 0.5 * Math.cos(2 * Math.PI * i / n));   // periodic Hann
  const nFrames = (len, win, hop) => (len < win ? 0 : 1 + Math.floor((len - win) / hop));
  // Magnitude spectrogram: frames x (win/2 + 1) bins, Hann window, no padding.
  function stft(x, win, hop) {
    const F = nFrames(x.length, win, hop), B = win / 2 + 1, w = hann(win);
    const out = new Float64Array(F * B), re = new Float64Array(win), im = new Float64Array(win);
    for (let f = 0; f < F; f++) {
      for (let i = 0; i < win; i++) { re[i] = x[f * hop + i] * w[i]; im[i] = 0; }
      fft(re, im);
      for (let b = 0; b < B; b++) out[f * B + b] = Math.hypot(re[b], im[b]);
    }
    return { F, B, mag: out };
  }
  const hzToMel = f => 2595 * Math.log10(1 + f / 700);
  const melToHz = m => 700 * (Math.pow(10, m / 2595) - 1);
  const SPEC = { fs: 8000, dur: 1.0, wins: [32, 64, 128, 256, 512, 1024] };
  // The three test signals of the spectrogram explorer (deterministic).
  function makeSignal(kind, fs, dur) {
    const n = Math.round(fs * dur), x = new Float64Array(n);
    if (kind === 'chirp') {               // linear chirp 200 Hz -> 3600 Hz over the whole signal
      const f0 = 200, f1 = 3600;
      for (let i = 0; i < n; i++) { const t = i / fs; x[i] = 0.8 * Math.sin(2 * Math.PI * (f0 * t + (f1 - f0) * t * t / (2 * dur))); }
    } else if (kind === 'tones') {        // two close tones (1000 and 1150 Hz) and a click at the middle
      for (let i = 0; i < n; i++) { const t = i / fs; x[i] = 0.4 * Math.sin(2 * Math.PI * 1000 * t) + 0.4 * Math.sin(2 * Math.PI * 1150 * t); }
      const c = Math.round(n / 2); x[c] += 6; x[c + 1] -= 3;
    } else {                              // voice-like hum: harmonics of a pitch that rises 150 -> 300 Hz
      let ph = 0;
      for (let i = 0; i < n; i++) {
        const t = i / fs, f0 = 150 + 150 * t / dur;
        ph += 2 * Math.PI * f0 / fs;
        let s = 0;
        for (let k = 1; k * f0 < fs / 2 - 50; k++) s += Math.sin(k * ph) / k;
        x[i] = 0.35 * s;
      }
    }
    return x;
  }

  // ---- image tokens ----
  const ceil = Math.ceil;
  const patchTokens = (w, h, p) => ceil(w / p) * ceil(h / p);
  // Native-resolution patches: scale down (never up) to the largest size whose long edge <= maxEdge
  // and whose patch count <= maxTok, keeping the aspect ratio (searched over the long-edge length in pixels).
  function nativeFit(w, h, p, maxEdge, maxTok) {
    const long = Math.max(w, h), r = Math.min(w, h) / long;
    const fits = L => { const s = Math.max(1, Math.round(L * r)); const [a, b] = w >= h ? [L, s] : [s, L]; return patchTokens(a, b, p) <= maxTok ? [a, b] : null; };
    for (let L = Math.min(long, maxEdge); L >= 1; L--) {
      const ok = fits(L);
      if (ok) return { w: ok[0], h: ok[1], tokens: patchTokens(ok[0], ok[1], p), resized: L !== long };
    }
    return { w: 1, h: 1, tokens: 1, resized: true };
  }
  // Tiles of size T plus one thumbnail: scale down until the tile grid has at most maxTiles tiles.
  function tileFit(w, h, T, maxTiles) {
    let s = 1, cols = ceil(w / T), rows = ceil(h / T);
    while (cols * rows > maxTiles) { s *= 0.98; cols = ceil(w * s / T); rows = ceil(h * s / T); }
    return { cols, rows, w: Math.round(w * s), h: Math.round(h * s) };
  }
  const STRAT = { size: 336, tile: 336, maxTiles: 6, maxEdge: 1568, maxTok: 1568 };
  function imageTokens(mode, w, h, p) {
    const per = ceil(STRAT.size / p) ** 2;
    if (mode === 'fixed') return { tokens: per, perTile: per, tiles: 1, cols: 1, rows: 1, w: STRAT.size, h: STRAT.size };
    if (mode === 'tiles') {
      const g = tileFit(w, h, STRAT.tile, STRAT.maxTiles), tpt = ceil(STRAT.tile / p) ** 2;
      return { tokens: (g.cols * g.rows + 1) * tpt, perTile: tpt, tiles: g.cols * g.rows, cols: g.cols, rows: g.rows, w: g.w, h: g.h };
    }
    const n = nativeFit(w, h, p, STRAT.maxEdge, STRAT.maxTok);
    return { tokens: n.tokens, perTile: n.tokens, tiles: 1, cols: ceil(n.w / p), rows: ceil(n.h / p), w: n.w, h: n.h, resized: n.resized };
  }

  // ---- voice-agent latency (toy stage times, milliseconds) ----
  const VOICE = { endpoint: 300, llmGen: 1500, ttsFull: 750, e2eModel: 400, axis: 6000 };
  // Stages from "you stop talking" (t = 0) to the first sound of the reply.
  function cascade(stt, ttft, tts, streaming) {
    const st = [];
    let t = 0;
    const add = (k, name, d) => { st.push({ k, name, a: t, b: t + d }); t += d; };
    add('end', 'end of turn', VOICE.endpoint);
    add('stt', 'speech-to-text', stt);
    add('llm', streaming ? 'model: first words' : 'model: whole reply', streaming ? ttft : ttft + VOICE.llmGen);
    add('tts', streaming ? 'text-to-speech: first audio' : 'text-to-speech: whole reply', streaming ? tts : tts + VOICE.ttsFull);
    return { stages: st, total: t };
  }
  function endToEnd() {
    return { stages: [{ k: 'end', name: 'end of turn', a: 0, b: VOICE.endpoint }, { k: 's2s', name: 'speech model: first audio', a: VOICE.endpoint, b: VOICE.endpoint + VOICE.e2eModel }], total: VOICE.endpoint + VOICE.e2eModel };
  }

  W.c13blib = { fft, hann, nFrames, stft, hzToMel, melToHz, makeSignal, SPEC, patchTokens, nativeFit, tileFit, imageTokens, STRAT, cascade, endToEnd, VOICE };
  if (typeof document === 'undefined') return;

  /* ======================= DOM helpers ======================= */
  const G = () => root.GD;
  const tok = n => G().css(n);
  const reduced = () => (G() && G().reducedMotion) ? G().reducedMotion() : false;
  const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const fmt = n => n.toLocaleString('en-US');
  function whenSeen(el, cb) {
    if (!('IntersectionObserver' in root)) { cb(); return { disconnect() {} }; }
    const io = new IntersectionObserver(es => { if (es.some(e => e.isIntersecting)) { io.disconnect(); cb(); } }, { threshold: 0.35 });
    io.observe(el);
    return io;
  }
  const rgbOf = name => G().rgb(tok(name));
  const mix = (a, b, t) => [0, 1, 2].map(i => Math.round(a[i] + (b[i] - a[i]) * t));

  if (!document.getElementById('c13b-style')) {
    const st = document.createElement('style'); st.id = 'c13b-style';
    st.textContent = `
.c13b-seg { display: inline-flex; flex-wrap: wrap; border: 1px solid var(--line); border-radius: 8px; overflow: hidden; }
.c13b-seg button { font: 600 .8em var(--ui); padding: .45em .6em; border: 0; border-right: 1px solid var(--line); background: var(--surface); color: var(--ink); cursor: pointer; }
.c13b-seg button:last-child { border-right: 0; }
.c13b-seg button.on { background: var(--p-blue); color: var(--surface); }
.c13b-lbl { font: 700 .74em var(--ui); color: var(--ink-2); margin-bottom: .2em; }
.c13b-msg { font: 400 .84em/1.45 var(--ui); background: var(--sunk); border-radius: 8px; padding: .5em .7em; display: grid; }
.c13b-msg > span { grid-area: 1 / 1; visibility: hidden; }
.c13b-msg > span.on { visibility: visible; }
.c13b-msg b { color: var(--ink); }
.c13b-canvas { width: 100%; display: block; border-radius: 6px; }`;
    document.head.appendChild(st);
  }
  function seg(label, items, cur, onPick) {
    const wrap = document.createElement('div');
    wrap.innerHTML = `<div class="c13b-lbl">${esc(label)}</div><div class="c13b-seg" role="group" aria-label="${esc(label)}">${items.map(([v, t]) => `<button type="button" data-v="${esc(v)}" aria-pressed="${v === cur}" class="${v === cur ? 'on' : ''}">${esc(t)}</button>`).join('')}</div>`;
    wrap.querySelectorAll('button').forEach(b => b.addEventListener('click', () => {
      wrap.querySelectorAll('button').forEach(x => { x.classList.toggle('on', x === b); x.setAttribute('aria-pressed', String(x === b)); });
      onPick(b.dataset.v);
    }));
    return wrap;
  }
  // A message box holding every possible text in one grid cell, so its height never changes.
  function msgBox(texts) {
    const d = document.createElement('div'); d.className = 'c13b-msg'; d.setAttribute('aria-live', 'polite');
    d.innerHTML = Object.keys(texts).map(k => `<span data-k="${esc(k)}">${texts[k]}</span>`).join('');
    return { el: d, show(k) { d.querySelectorAll('span').forEach(s => s.classList.toggle('on', s.dataset.k === k)); } };
  }

  /* ====================================================================
     c13bspec: spectrogram explorer
     ==================================================================== */
  W.c13bspec = function (el) {
    const id = 'c13bspec' + (++uid), fs = SPEC.fs;
    const S = { kind: el.dataset.signal || 'chirp', wi: 3, mel: false, cache: null, sig: null };
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Spectrogram explorer')}</b><span class="mini">${fmt(fs)} samples per second, 1 second of sound</span></div>
      <div class="bench-b">
        <div class="panel"><canvas class="c13b-canvas" aria-label="Top: the waveform of the chosen signal, with the analysis window marked in orange. Bottom: its spectrogram, time across and frequency up, brighter where there is more energy."></canvas></div>
        <div class="panel" data-r="ctl"></div>
      </div>`;
    const cv = el.querySelector('canvas'), ctl = el.querySelector('[data-r=ctl]'), $ = s => el.querySelector(s);
    ctl.append(seg('Signal', [['chirp', 'Chirp'], ['tones', 'Two tones + click'], ['hum', 'Voice-like hum']], S.kind, v => { S.kind = v; S.sig = null; S.cache = null; update(); }));
    const sl = document.createElement('div'); sl.className = 'ctl';
    sl.innerHTML = `<div class="r"><label for="${id}-w">Window length</label><output id="${id}-wo"></output></div><input type="range" id="${id}-w" min="0" max="${SPEC.wins.length - 1}" step="1" value="${S.wi}">`;
    ctl.append(sl);
    const ck = document.createElement('label'); ck.className = 'chk';
    ck.innerHTML = `<input type="checkbox" id="${id}-m"> Mel frequency axis`;
    ctl.append(ck);
    const mt = document.createElement('div'); mt.className = 'metrics';
    mt.innerHTML = '<div><b data-m="ms">-</b><span>window</span></div><div><b data-m="df">-</b><span>frequency step</span></div><div><b data-m="dt">-</b><span>time step</span></div>';
    ctl.append(mt);
    const msg = msgBox({
      short: '<b>Short window:</b> sharp in time, blurred in frequency. The click is a thin line; the two close tones merge.',
      mid: '<b>Middle window:</b> a compromise. Speech systems use about 25 ms.',
      long: '<b>Long window:</b> sharp in frequency, blurred in time. The close tones separate; the click smears.'
    });
    ctl.append(msg.el);

    function compute() {
      if (!S.sig) S.sig = makeSignal(S.kind, fs, SPEC.dur);
      const win = SPEC.wins[S.wi], hop = win / 4;
      if (!S.cache || S.cache.win !== win) {
        const r = stft(S.sig, win, hop);
        let mx = 1e-12; for (let i = 0; i < r.mag.length; i++) if (r.mag[i] > mx) mx = r.mag[i];
        const db = new Float64Array(r.mag.length);
        for (let i = 0; i < r.mag.length; i++) db[i] = Math.max(-60, 20 * Math.log10(r.mag[i] / mx + 1e-12));
        S.cache = { win, hop, F: r.F, B: r.B, db };
      }
      return S.cache;
    }
    function update() {
      const win = SPEC.wins[S.wi];
      $('#' + id + '-wo').textContent = `${win} samples = ${(1000 * win / fs).toFixed(0)} ms`;
      $('[data-m=ms]').textContent = (1000 * win / fs).toFixed(0) + ' ms';
      $('[data-m=df]').textContent = (fs / win).toFixed(fs / win < 10 ? 1 : 0) + ' Hz';
      $('[data-m=dt]').textContent = (1000 * win / 4 / fs).toFixed(1) + ' ms';
      msg.show(S.wi <= 1 ? 'short' : S.wi >= 4 ? 'long' : 'mid');
      draw();
    }
    function draw() {
      if (!cv.offsetParent) return;
      const c = compute();
      const { ctx, w, h } = G().fit(cv, 1.55);
      const ink2 = tok('--ink-2'), line = tok('--line'), font = tok('--ui');
      ctx.clearRect(0, 0, w, h);
      const fsz = Math.max(10, Math.round(w / 46));
      const L = Math.round(fsz * 3.4), R = 6, T = 4, wh = Math.round(h * 0.22), gap = Math.round(fsz * 1.0), B = Math.round(fsz * 1.9);
      const sy = T + wh + gap, sh = h - sy - B, pw = w - L - R;
      // waveform: min/max per pixel column
      const x = S.sig;
      ctx.strokeStyle = tok('--p-teal'); ctx.lineWidth = 1;
      ctx.beginPath();
      for (let px = 0; px < pw; px++) {
        const a = Math.floor(px / pw * x.length), b = Math.max(a + 1, Math.floor((px + 1) / pw * x.length));
        let lo = 1e9, hi = -1e9; for (let i = a; i < b; i++) { if (x[i] < lo) lo = x[i]; if (x[i] > hi) hi = x[i]; }
        const yc = T + wh / 2, k = wh / 2 / 1.6;
        ctx.moveTo(L + px + .5, yc - Math.min(1.6, hi) * k); ctx.lineTo(L + px + .5, yc - Math.max(-1.6, lo) * k + 0.5);
      }
      ctx.stroke();
      ctx.fillStyle = ink2; ctx.font = `600 ${fsz}px ${font}`; ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
      ctx.fillText('wave', L - 6, T + wh / 2);
      // the analysis window, drawn to scale on the waveform
      const ww = Math.max(2, pw * c.win / x.length);
      ctx.fillStyle = tok('--p-orange'); ctx.globalAlpha = 0.25; ctx.fillRect(L + pw * 0.06, T, ww, wh); ctx.globalAlpha = 1;
      ctx.strokeStyle = tok('--p-orange'); ctx.lineWidth = 1.5; ctx.strokeRect(L + pw * 0.06 + .5, T + .5, ww, wh - 1);
      // spectrogram image: rows on a linear or Mel axis
      const rows = 160, img = ctx.createImageData(c.F, rows);
      const c0 = rgbOf('--surface'), c1 = rgbOf('--p-blue'), c2 = rgbOf('--p-orange');
      const top = S.mel ? hzToMel(fs / 2) : fs / 2;
      for (let r = 0; r < rows; r++) {
        const v = (rows - r - 0.5) / rows * top, f = S.mel ? melToHz(v) : v;
        const bin = Math.min(c.B - 1, Math.round(f / (fs / 2) * (c.B - 1)));
        for (let fr = 0; fr < c.F; fr++) {
          const t = (c.db[fr * c.B + bin] + 60) / 60, col = t < 0.5 ? mix(c0, c1, t * 2) : mix(c1, c2, (t - 0.5) * 2);
          const o = 4 * (r * c.F + fr); img.data[o] = col[0]; img.data[o + 1] = col[1]; img.data[o + 2] = col[2]; img.data[o + 3] = 255;
        }
      }
      const off = document.createElement('canvas'); off.width = c.F; off.height = rows; off.getContext('2d').putImageData(img, 0, 0);
      ctx.fillStyle = tok('--surface'); ctx.fillRect(L, sy, pw, sh);
      ctx.imageSmoothingEnabled = false;
      // frame f covers samples [f*hop, f*hop + win): draw each column at its center time
      const x0 = L + pw * (c.win / 2) / x.length, x1 = L + pw * ((c.F - 1) * c.hop + c.win / 2) / x.length;
      const cw = (x1 - x0) / Math.max(1, c.F - 1);
      ctx.drawImage(off, x0 - cw / 2, sy, cw * c.F, sh);
      ctx.strokeStyle = line; ctx.lineWidth = 1; ctx.strokeRect(L + .5, sy + .5, pw - 1, sh - 1);
      // axes
      ctx.fillStyle = ink2; ctx.textAlign = 'right';
      [0, 500, 1000, 2000, 3000, 4000].forEach(f => {
        const v = S.mel ? hzToMel(f) / top : f / top, y = sy + sh - v * sh;
        ctx.fillText(f >= 1000 ? (f / 1000) + 'k' : String(f), L - 5, Math.min(sy + sh - fsz / 2, Math.max(sy + fsz / 2, y)));
        ctx.strokeStyle = line; ctx.beginPath(); ctx.moveTo(L - 3, y); ctx.lineTo(L, y); ctx.stroke();
      });
      ctx.save(); ctx.translate(fsz * 0.7, sy + sh / 2); ctx.rotate(-Math.PI / 2); ctx.textAlign = 'center';
      ctx.fillText(S.mel ? 'Hz (Mel spacing)' : 'frequency, Hz', 0, 0); ctx.restore();
      ctx.textAlign = 'center'; ctx.textBaseline = 'top';
      [0, 0.25, 0.5, 0.75, 1].forEach(t => ctx.fillText(t + ' s', Math.min(w - R - fsz, Math.max(L + fsz, L + t * pw)), sy + sh + 4));
    }
    $('#' + id + '-w').addEventListener('input', e => { S.wi = +e.target.value; update(); });
    $('#' + id + '-m').addEventListener('change', e => { S.mel = e.target.checked; draw(); });
    update();
    return { redraw: draw, onSlide: draw, destroy() {} };
  };

  /* ====================================================================
     c13btokens: how many tokens does one image cost?
     ==================================================================== */
  W.c13btokens = function (el) {
    const id = 'c13btok' + (++uid);
    const IMGS = { photo: [4032, 3024, 'phone photo'], shot: [1920, 1080, 'screenshot'], page: [1700, 2200, 'scanned page'], small: [640, 480, 'small image'] };
    const PATCH = [14, 16, 28], CTX = { '32k': 32000, '200k': 200000, '1m': 1000000 };
    const S = { img: 'shot', mode: 'fixed', pi: 0, ctx: '200k' };
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Image tokens')}</b><span class="mini">one image in, how many tokens out?</span></div>
      <div class="bench-b">
        <div class="panel"><canvas class="c13b-canvas" aria-label="The image as the encoder sees it, cut into a grid of patches; each patch becomes one token. A bar below shows the share of the context window the image uses."></canvas></div>
        <div class="panel" data-r="ctl"></div>
      </div>`;
    const cv = el.querySelector('canvas'), ctl = el.querySelector('[data-r=ctl]'), $ = s => el.querySelector(s);
    ctl.append(seg('Image', Object.keys(IMGS).map(k => [k, IMGS[k][2]]), S.img, v => { S.img = v; update(); }));
    ctl.append(seg('How the model reads it', [['fixed', 'resize to 336'], ['tiles', 'tiles + thumbnail'], ['native', 'native patches']], S.mode, v => { S.mode = v; update(); }));
    const sl = document.createElement('div'); sl.className = 'ctl';
    sl.innerHTML = `<div class="r"><label for="${id}-p">Patch size</label><output id="${id}-po"></output></div><input type="range" id="${id}-p" min="0" max="2" step="1" value="0">`;
    ctl.append(sl);
    ctl.append(seg('Context window', [['32k', '32K'], ['200k', '200K'], ['1m', '1M']], S.ctx, v => { S.ctx = v; update(); }));
    const mt = document.createElement('div'); mt.className = 'metrics';
    mt.innerHTML = '<div><b data-m="tok">-</b><span>image tokens</span></div><div><b data-m="pct">-</b><span>of the context</span></div><div><b data-m="fit">-</b><span>images that fit</span></div>';
    ctl.append(mt);
    const msg = msgBox({
      fixed: '<b>Resize to 336 × 336:</b> every image costs the same, but a big page shrinks so much that small text is lost.',
      tiles: '<b>Tiles + thumbnail:</b> up to 6 tiles of 336 × 336 keep the detail; one shrunk copy gives the whole view.',
      native: '<b>Native patches:</b> the cost grows with the pixels, up to a cap (long edge 1568 px, at most 1568 tokens).'
    });
    ctl.append(msg.el);
    let R = null;
    function update() {
      const p = PATCH[S.pi], [w, h] = IMGS[S.img];
      R = imageTokens(S.mode, w, h, p);
      $('#' + id + '-po').textContent = `${p} × ${p} pixels`;
      const C = CTX[S.ctx], pc = 100 * R.tokens / C;
      $('[data-m=tok]').textContent = fmt(R.tokens);
      $('[data-m=pct]').textContent = (pc < 1 ? pc.toFixed(2) : pc.toFixed(1)) + ' %';
      $('[data-m=fit]').textContent = fmt(Math.floor(C / R.tokens));
      msg.show(S.mode);
      draw();
    }
    function picture(ctx, x, y, w, h) {   // a simple landscape so the box reads as an image
      ctx.save(); ctx.beginPath(); ctx.rect(x, y, w, h); ctx.clip();
      ctx.fillStyle = tok('--p-blue-soft'); ctx.fillRect(x, y, w, h);
      ctx.fillStyle = tok('--p-gold'); ctx.beginPath(); ctx.arc(x + w * 0.78, y + h * 0.26, Math.min(w, h) * 0.1, 0, 7); ctx.fill();
      ctx.fillStyle = tok('--p-green-soft'); ctx.strokeStyle = tok('--p-green'); ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(x, y + h); ctx.lineTo(x + w * 0.3, y + h * 0.45); ctx.lineTo(x + w * 0.5, y + h * 0.7); ctx.lineTo(x + w * 0.68, y + h * 0.52); ctx.lineTo(x + w, y + h * 0.85); ctx.lineTo(x + w, y + h); ctx.closePath(); ctx.fill(); ctx.stroke();
      ctx.restore();
    }
    function grid(ctx, x, y, w, h, cols, rows, color, alpha) {   // grid lines; skipped when they would be closer than 2.5 px
      ctx.strokeStyle = color; ctx.globalAlpha = alpha; ctx.lineWidth = 1; ctx.beginPath();
      if (cols <= w / 2.5) for (let i = 1; i < cols; i++) { const gx = Math.round(x + i * w / cols) + .5; ctx.moveTo(gx, y); ctx.lineTo(gx, y + h); }
      if (rows <= h / 2.5) for (let j = 1; j < rows; j++) { const gy = Math.round(y + j * h / rows) + .5; ctx.moveTo(x, gy); ctx.lineTo(x + w, gy); }
      ctx.stroke(); ctx.globalAlpha = 1;
    }
    function draw() {
      if (!cv.offsetParent || !R) return;
      const { ctx, w, h } = G().fit(cv, 1.45);
      ctx.clearRect(0, 0, w, h);
      const ink = tok('--ink'), ink2 = tok('--ink-2'), line = tok('--line'), font = tok('--ui'), blue = tok('--p-blue'), purple = tok('--p-purple');
      const fsz = Math.max(10, Math.round(w / 44)), barH = Math.round(fsz * 1.5), foot = barH + fsz * 2.6;
      const areaW = w - 12, areaH = h - foot - fsz * 1.6, p = PATCH[S.pi], g = ceil(STRAT.size / p);
      const [ow, oh] = IMGS[S.img];
      ctx.font = `600 ${fsz}px ${font}`; ctx.textBaseline = 'top'; ctx.fillStyle = ink2; ctx.textAlign = 'left';
      const label = S.mode === 'fixed' ? `${ow} × ${oh} squeezed to 336 × 336: ${g} × ${g} patches`
        : S.mode === 'tiles' ? `${R.cols} × ${R.rows} tiles of 336 px (${fmt(R.perTile)} tokens each) + thumbnail`
          : `${ow} × ${oh}${R.resized ? ' → ' + R.w + ' × ' + R.h : ''}: ${R.cols} × ${R.rows} patches`;
      ctx.fillText(label, 6, 2);
      const y0 = fsz * 1.6;
      if (S.mode === 'tiles') {
        // tile grid on the left (the scaled image, padded to whole tiles), thumbnail on the right
        const thumbW = areaW * 0.22, gw = areaW - thumbW - 14;
        const sc = Math.min(gw / (R.cols * 336), areaH / (R.rows * 336)), iw = R.cols * 336 * sc, ih = R.rows * 336 * sc;
        const ix = 6, iy = y0 + (areaH - ih) / 2;
        ctx.fillStyle = tok('--sunk'); ctx.fillRect(ix, iy, iw, ih);
        picture(ctx, ix, iy, R.w * sc, R.h * sc);
        grid(ctx, ix, iy, iw, ih, R.cols * g, R.rows * g, blue, 0.35);
        ctx.lineWidth = 2.5; ctx.strokeStyle = purple; ctx.strokeRect(ix, iy, iw, ih); grid(ctx, ix, iy, iw, ih, R.cols, R.rows, purple, 1);
        const ts = Math.min(thumbW, areaH * 0.6), tx = ix + gw + 14, ty = y0 + (areaH - ts) / 2;
        picture(ctx, tx, ty, ts, ts); grid(ctx, tx, ty, ts, ts, g, g, blue, 0.35);
        ctx.strokeStyle = purple; ctx.lineWidth = 2.5; ctx.strokeRect(tx, ty, ts, ts);
        ctx.fillStyle = ink2; ctx.textAlign = 'center'; ctx.fillText('thumbnail', tx + ts / 2, ty + ts + 4);
      } else {
        const iw0 = S.mode === 'fixed' ? 336 : R.cols * p, ih0 = S.mode === 'fixed' ? 336 : R.rows * p;
        const sc = Math.min(areaW / iw0, areaH / ih0), iw = iw0 * sc, ih = ih0 * sc, ix = 6 + (areaW - iw) / 2, iy = y0 + (areaH - ih) / 2;
        picture(ctx, ix, iy, S.mode === 'fixed' ? iw : R.w * sc, S.mode === 'fixed' ? ih : R.h * sc);
        grid(ctx, ix, iy, iw, ih, S.mode === 'fixed' ? g : R.cols, S.mode === 'fixed' ? g : R.rows, blue, 0.45);
        ctx.strokeStyle = blue; ctx.lineWidth = 2; ctx.strokeRect(ix, iy, iw, ih);
      }
      // the context window as a bar
      const by = h - barH - fsz * 1.5, C = CTX[S.ctx], frac = Math.min(1, R.tokens / C);
      ctx.fillStyle = tok('--sunk'); ctx.fillRect(6, by, w - 12, barH);
      ctx.fillStyle = tok('--p-orange'); ctx.fillRect(6, by, Math.max(2, (w - 12) * frac), barH);
      ctx.strokeStyle = line; ctx.lineWidth = 1; ctx.strokeRect(6.5, by + .5, w - 13, barH - 1);
      ctx.fillStyle = ink; ctx.textAlign = 'left'; ctx.textBaseline = 'top';
      ctx.fillText(`context window, ${S.ctx.toUpperCase()} tokens: the image uses the orange part`, 6, by + barH + 3);
    }
    $('#' + id + '-p').addEventListener('input', e => { S.pi = +e.target.value; update(); });
    update();
    return { redraw: draw, onSlide: draw, destroy() {} };
  };

  /* ====================================================================
     c13bvoice: where does the time go in a voice agent?
     ==================================================================== */
  W.c13bvoice = function (el) {
    const id = 'c13bvoice' + (++uid);
    const S = { stt: 300, ttft: 500, tts: 250, streaming: true, t: 0 };
    let raf = 0, last = 0, seen = null;
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Voice-agent latency')}</b><span class="mini">toy stage times; the green marks are averages OpenAI reported</span></div>
      <div class="bench-b">
        <div class="panel"><canvas class="c13b-canvas" aria-label="Two timelines that start when you stop talking. Top: the cascade of end-of-turn detection, speech-to-text, the language model and text-to-speech. Bottom: one end-to-end speech model. Each ends at the first sound of the reply."></canvas></div>
        <div class="panel" data-r="ctl"></div>
      </div>`;
    const cv = el.querySelector('canvas'), ctl = el.querySelector('[data-r=ctl]'), $ = s => el.querySelector(s);
    const tEnd = () => Math.max(cascade(S.stt, S.ttft, S.tts, S.streaming).total, endToEnd().total) + 150;
    const mkSl = (k, label, min, max, step) => {
      const d = document.createElement('div'); d.className = 'ctl';
      d.innerHTML = `<div class="r"><label for="${id}-${k}">${esc(label)}</label><output id="${id}-${k}o"></output></div><input type="range" id="${id}-${k}" min="${min}" max="${max}" step="${step}" value="${S[k]}">`;
      d.querySelector('input').addEventListener('input', e => { S[k] = +e.target.value; stop(); S.t = tEnd(); update(); });
      ctl.append(d);
    };
    mkSl('stt', 'Speech-to-text', 100, 1500, 50);
    mkSl('ttft', 'Language model: time to first words', 100, 2000, 50);
    mkSl('tts', 'Text-to-speech: time to first audio', 100, 1000, 50);
    const ck = document.createElement('label'); ck.className = 'chk';
    ck.innerHTML = `<input type="checkbox" id="${id}-s" checked> Stream: each stage starts on partial output`;
    ctl.append(ck);
    const bt = document.createElement('div'); bt.className = 'btns';
    bt.innerHTML = '<button type="button" class="btn primary" data-a="play">Replay</button>';
    ctl.append(bt);
    const mt = document.createElement('div'); mt.className = 'metrics';
    mt.innerHTML = '<div><b data-m="c">-</b><span>cascade</span></div><div><b data-m="e">-</b><span>end-to-end</span></div><div><b data-m="r">-</b><span>ratio</span></div>';
    ctl.append(mt);
    const msg = msgBox({
      stream: '<b>Streaming:</b> each stage starts on the first output of the one before, so only the first-output times add up.',
      batch: '<b>No streaming:</b> each stage waits for the whole output of the one before. The whole reply is written, then spoken.'
    });
    ctl.append(msg.el);
    function update() {
      ['stt', 'ttft', 'tts'].forEach(k => { $('#' + id + '-' + k + 'o').textContent = S[k] + ' ms'; });
      const c = cascade(S.stt, S.ttft, S.tts, S.streaming).total, e = endToEnd().total;
      $('[data-m=c]').textContent = (c / 1000).toFixed(2) + ' s';
      $('[data-m=e]').textContent = (e / 1000).toFixed(2) + ' s';
      $('[data-m=r]').textContent = (c / e).toFixed(1) + '×';
      msg.show(S.streaming ? 'stream' : 'batch');
      draw();
    }
    const COL = { end: '--p-slate', stt: '--p-teal', llm: '--p-purple', tts: '--p-gold', s2s: '--p-rose' };
    function draw() {
      if (!cv.offsetParent) return;
      const { ctx, w, h } = G().fit(cv, 1.5);
      ctx.clearRect(0, 0, w, h);
      const ink = tok('--ink'), ink2 = tok('--ink-2'), line = tok('--line'), font = tok('--ui');
      const fsz = Math.max(10, Math.round(w / 46)), L = 8, Rr = 8, ax = VOICE.axis, pw = w - L - Rr;
      const X = t => L + Math.min(1, t / ax) * pw;
      const lanes = [{ name: 'Cascade: three models', r: cascade(S.stt, S.ttft, S.tts, S.streaming) }, { name: 'End-to-end: one speech model', r: endToEnd() }];
      const laneH = (h - fsz * 6) / 2, barH = Math.min(laneH * 0.4, fsz * 2.2);
      ctx.textBaseline = 'middle';
      lanes.forEach((ln, i) => {
        const y = fsz * 1.2 + i * (laneH + fsz * 1.2);
        ctx.fillStyle = ink; ctx.textAlign = 'left'; ctx.font = `700 ${Math.round(fsz * 1.05)}px ${font}`;
        ctx.fillText(ln.name, L, y);
        ctx.font = `600 ${fsz}px ${font}`;
        const by = y + fsz * 0.9;
        ctx.fillStyle = tok('--sunk'); ctx.fillRect(L, by, pw, barH);
        ln.r.stages.forEach(s => {
          if (S.t <= s.a) return;
          const b = Math.min(S.t, s.b);
          ctx.fillStyle = tok(COL[s.k]); ctx.fillRect(X(s.a), by, Math.max(1, X(b) - X(s.a)), barH);
        });
        // legend under the bar: one swatch and name per stage, at fixed places, shown once the stage is done
        let lx = L, ly = by + barH + fsz * 0.95;
        const sw = fsz * 0.8;
        ctx.textAlign = 'left';
        ln.r.stages.forEach(s => {
          const tw = ctx.measureText(s.name).width;
          if (lx + sw + 4 + tw > w - Rr) { lx = L; ly += fsz * 1.3; }
          if (S.t >= s.b) {
            ctx.fillStyle = tok(COL[s.k]); ctx.fillRect(lx, ly - sw / 2, sw, sw);
            ctx.fillStyle = ink2; ctx.fillText(s.name, lx + sw + 4, ly);
          }
          lx += sw + 4 + tw + fsz * 1.1;
        });
        if (S.t >= ln.r.total) {
          const fx = X(ln.r.total), txt = `first sound: ${(ln.r.total / 1000).toFixed(2)} s`;
          ctx.font = `700 ${fsz}px ${font}`;
          const right = fx + 6 + ctx.measureText(txt).width > w - Rr;
          ctx.strokeStyle = ink; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(fx, by - 4); ctx.lineTo(fx, by + barH + 4); ctx.stroke();
          ctx.fillStyle = ink; ctx.textAlign = right ? 'right' : 'left';
          // no room right of the bar: put it at the end of the lane's title row, off the colored bar
          if (right) ctx.fillText(txt, w - Rr, y); else ctx.fillText(txt, fx + 6, by + barH / 2);
          ctx.font = `600 ${fsz}px ${font}`;
        }
      });
      // time axis with the two reported averages
      const ay = h - fsz * 2.8;
      ctx.strokeStyle = line; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(L, ay); ctx.lineTo(L + pw, ay); ctx.stroke();
      ctx.fillStyle = ink2; ctx.textAlign = 'center'; ctx.textBaseline = 'top';
      for (let s = 0; s <= ax / 1000; s++) { const x = X(s * 1000); ctx.beginPath(); ctx.moveTo(x, ay); ctx.lineTo(x, ay + 4); ctx.stroke(); ctx.fillText(s + ' s', Math.min(w - Rr - fsz, Math.max(L + fsz, x)), ay + 5); }
      const marks = [[320, 'GPT-4o average, 0.32 s'], [5400, 'older 3-model Voice Mode, 5.4 s']];
      ctx.strokeStyle = tok('--p-green'); ctx.setLineDash([4, 4]); ctx.lineWidth = 1.5;
      marks.forEach(([t]) => { const x = X(t); ctx.beginPath(); ctx.moveTo(x, fsz * 0.4); ctx.lineTo(x, ay); ctx.stroke(); });
      ctx.setLineDash([]); ctx.fillStyle = tok('--p-green');
      marks.forEach(([t, s], i) => { const x = X(t); ctx.textAlign = i ? 'right' : 'left'; ctx.fillText(s, x + (i ? -4 : 4), ay + fsz * 1.4); });
    }
    function stop() { cancelAnimationFrame(raf); raf = 0; }
    function play() {
      stop();
      if (reduced()) { S.t = tEnd(); draw(); return; }
      S.t = 0; last = 0;
      const total = tEnd(), secs = Math.min(4.5, 1.2 + total / 1500);
      const step = ts => {
        if (!cv.offsetParent) { stop(); S.t = tEnd(); return; }
        if (!last) last = ts;
        S.t = Math.min(total, S.t + (ts - last) / 1000 * total / secs); last = ts;
        draw();
        if (S.t < total) raf = requestAnimationFrame(step); else raf = 0;
      };
      raf = requestAnimationFrame(step);
    }
    $('#' + id + '-s').addEventListener('change', e => { S.streaming = e.target.checked; stop(); S.t = tEnd(); update(); play(); });
    $('[data-a=play]').onclick = play;
    S.t = tEnd(); update();
    seen = whenSeen(el, () => { if (!reduced()) play(); });
    return { redraw: draw, onSlide() { draw(); }, destroy() { stop(); seen && seen.disconnect(); } };
  };
})();
