/* Chapter 11 (Transformers and large language models), tenth widget file: Section 11.10 (efficient inference).
   c11lib10   the arithmetic behind the widgets, also run by tools/figures/fig1110.py (with node) to check its numbers:
              MODELS   three model shapes (layers, attention heads, key-value heads, head size, parameters);
              DEVICES  memory size and peak memory bandwidth of a few chips;
              weightBytes, kvPerToken, kvBytes, tokBound (an upper bound for one sequence: bandwidth / bytes read per token);
              kvWork   token positions whose keys and values are computed, with and without a KV cache;
              quantize symmetric absmax quantization per group of weights; WEIGHTS: 96 seeded weights, one optional outlier.
              Sizes are in decimal gigabytes: 1 GB = 10^9 bytes.
   c11fit     will it fit? model, bits per weight, context, batch, KV-cache bits and chip: weights + KV cache against memory.
   c11kv      an animation of decoding with and without a KV cache: which keys and values are computed at every step.
   c11quant   quantize 96 weights: bits, group size and an outlier; the grid, the rounding error and the size.
   Contract: Widgets.NAME(el, ctx) -> { redraw(), onSlide?(), destroy?() }. Fixed height in every state. */
(function () {
  'use strict';
  const root = typeof window !== 'undefined' ? window : globalThis;
  const W = (root.Widgets = root.Widgets || {});
  let uid = 0;
  const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  function rng(seed) {
    let a = seed >>> 0;
    return () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  }

  /* ---------------- model shapes and chips ---------------- */
  // L layers, h query heads, kv key-value heads, dh head size, P parameters (from the models' published configurations)
  const MODELS = [
    { key: '1b', name: '1B', full: 'Llama 3.2 1B', P: 1.24e9, L: 16, h: 32, kv: 8, dh: 64 },
    { key: '8b', name: '8B', full: 'Llama 3 8B', P: 8.03e9, L: 32, h: 32, kv: 8, dh: 128 },
    { key: '70b', name: '70B', full: 'Llama 3 70B', P: 70.6e9, L: 80, h: 64, kv: 8, dh: 128 }
  ];
  // memory in GB and peak memory bandwidth in GB/s (vendor specifications: Apple MacBook Pro M4 Pro tech specs,
  // NVIDIA Ada architecture whitepaper table 2, NVIDIA A100 80GB SXM and H100 SXM data-center pages)
  const DEVICES = [
    { key: 'lap', name: 'laptop (M4 Pro), 24 GB', mem: 24, bw: 273 },
    { key: '4090', name: 'RTX 4090, 24 GB', mem: 24, bw: 1008 },
    { key: 'a100', name: 'A100 SXM, 80 GB', mem: 80, bw: 2039 },
    { key: 'h100', name: 'H100 SXM, 80 GB', mem: 80, bw: 3350 }
  ];
  const GB = 1e9;
  const weightBytes = (P, bits) => P * bits / 8;
  const kvPerToken = (m, bits) => 2 * m.L * m.kv * m.dh * (bits || 16) / 8;      // a key and a value per layer and KV head
  const kvBytes = (m, ctx, batch, bits) => kvPerToken(m, bits) * ctx * (batch || 1);
  // decoding one token reads every weight once and the whole KV cache of its sequence: an upper bound on tokens per second
  const tokBound = (bwGBs, bytesPerToken) => bwGBs * GB / bytesPerToken;
  // a prompt of p tokens (one prefill pass) and then s decoding steps, each feeding one new token:
  // token positions whose keys and values are computed. Without a cache step k recomputes all p + k positions.
  const kvWork = (p, s) => ({ without: p * (s + 1) + s * (s + 1) / 2, with: p + s });

  /* ---------------- quantization ---------------- */
  // symmetric absmax: s = max|w| / (2^(b-1) - 1) per group, q = round(w / s), w is stored as s * q
  function quantize(w, bits, group) {
    const qmax = Math.pow(2, bits - 1) - 1, g = group || w.length, q = [], deq = [], scales = [];
    for (let a = 0; a < w.length; a += g) {
      const part = w.slice(a, a + g), mx = Math.max.apply(null, part.map(Math.abs)), s = mx / qmax || 1;
      scales.push(s);
      part.forEach(v => { const k = Math.max(-qmax, Math.min(qmax, Math.round(v / s))); q.push(k); deq.push(s * k); });
    }
    return { q, deq, scales, qmax };
  }
  const rmse = (a, b) => Math.sqrt(a.reduce((s, v, i) => s + (v - b[i]) * (v - b[i]), 0) / a.length);
  // 96 weights from a standard normal distribution (seeded Box-Muller), and the same with one outlier of size 8
  const NW = 96, OUT = 37, OUTV = 8;
  const WEIGHTS = (() => {
    const u = rng(11), w = [];
    while (w.length < NW) {
      const a = u() || 1e-12, b = u(), r = Math.sqrt(-2 * Math.log(a));
      w.push(r * Math.cos(2 * Math.PI * b), r * Math.sin(2 * Math.PI * b));
    }
    return w.slice(0, NW).map(v => Math.round(v * 1000) / 1000);
  })();
  const withOutlier = () => WEIGHTS.map((v, i) => (i === OUT ? OUTV : v));

  W.c11lib10 = { rng, MODELS, DEVICES, GB, weightBytes, kvPerToken, kvBytes, tokBound, kvWork, quantize, rmse, WEIGHTS, OUT, OUTV, withOutlier };
  if (typeof document === 'undefined') return;

  const G = () => root.GD;
  const reduced = () => (G() && G().reducedMotion) ? G().reducedMotion() : false;
  const pal = n => `--pc:var(--p-${n});--ps:var(--p-${n}-soft)`;
  const visible = el => el.isConnected && el.getClientRects().length > 0;
  function whenSeen(el, cb) {
    if (!('IntersectionObserver' in root)) { cb(); return { disconnect() {} }; }
    const io = new IntersectionObserver(es => { if (es.some(e => e.isIntersecting)) { io.disconnect(); cb(); } }, { threshold: 0.35 });
    io.observe(el); return io;
  }
  const fGB = b => { const g = b / GB; return g >= 100 ? g.toFixed(0) : g >= 10 ? g.toFixed(1) : g.toFixed(2); };

  if (!document.getElementById('c11j-style')) {
    const st = document.createElement('style'); st.id = 'c11j-style';
    st.textContent = `
.c11-j.bench-b { grid-template-columns: minmax(0, 1.9fr) minmax(0, 1fr); align-items: start; }
.c11-j svg { width: 100%; height: auto; display: block; max-height: 19em; }
.c11-j .panel { display: grid; gap: .55em; }
.c11-j .metrics { margin: 0; }
.c11-j .metrics b { display: block; white-space: nowrap; overflow: hidden; }
.c11-j .say { font: 400 .82em/1.45 var(--ui); background: var(--sunk); border-radius: 8px; padding: .45em .7em; overflow: hidden; height: 4.6em; }
.c11-j .say b { color: var(--ink); }
.c11-j text { font: 600 12px var(--ui); fill: var(--ink-2); }
.c11-j text.ink { fill: var(--ink); }
.c11-j text.sm { font-size: 11px; font-weight: 500; }
.c11-j .pf { fill: var(--ps); stroke: var(--pc); stroke-width: 1.4; }
.c11-j .ps { stroke: var(--pc); fill: none; }
.c11-j .pd { fill: var(--pc); }
.c11-j .pt { fill: var(--pc); }
.c11-j select { font: inherit; font-size: .9em; padding: .2em .4em; border-radius: 6px; border: 1px solid var(--line); background: var(--surface); color: var(--ink); max-width: 100%; }
.c11-j .sel { display: grid; grid-template-columns: auto minmax(0, 1fr); gap: .35em .6em; align-items: center; font: 500 .85em var(--ui); }
.c11-kvw.bench-b { grid-template-columns: minmax(0, 1fr); }
.c11-kvw .panel { grid-template-columns: auto minmax(0, 1fr); align-items: center; }
.c11-kvw .say { height: 3.2em; }
@container (max-width: 860px) { .c11-j.bench-b { grid-template-columns: minmax(0, 1fr); } }
@media (max-width: 640px) { .c11-j .say { height: 7.2em; } .c11-kvw .panel { grid-template-columns: minmax(0, 1fr); } .c11-kvw .say { height: 5.9em; } }
`;
    document.head.appendChild(st);
  }
  const L = W.c11lib10;
  const ctl = (n, id, label, max, val) => `<div class="ctl"><div class="r"><label for="${id}${n}">${label}</label><output id="${id}o${n}"></output></div><input type="range" id="${id}${n}" min="0" max="${max}" step="1" value="${val}"></div>`;

  /* ====================================================================
     c11fit: will it fit? weights + KV cache against the chip's memory
     ==================================================================== */
  W.c11fit = function (el) {
    const n = ++uid, BITS = [16, 8, 6, 4, 3], CTX = [512, 1024, 2048, 4096, 8192, 16384, 32768, 131072], BATCH = [1, 2, 4, 8, 16, 32, 64];
    const kfmt = c => (c >= 1024 ? (c / 1024) + 'k' : String(c));
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Will it fit?')}</b><span class="mini">memory for the weights and the KV cache, and the speed limit set by memory bandwidth (1 GB = 10⁹ bytes)</span></div>
      <div class="bench-b c11-j c11-fit">
        <div><svg viewBox="0 0 560 250" role="img" aria-labelledby="c11fit-d${n}"><desc id="c11fit-d${n}">A bar of the memory needed, split into the weights and the KV cache, drawn against the chip's memory, and a second bar of the bytes read for every generated token, with the tokens-per-second limit.</desc></svg></div>
        <div class="panel">
          <div class="sel"><label for="c11fit-m${n}">model</label><select id="c11fit-m${n}">${L.MODELS.map((m, i) => `<option value="${i}"${i === 1 ? ' selected' : ''}>${m.name} (${m.full})</option>`).join('')}</select>
          <label for="c11fit-g${n}">chip</label><select id="c11fit-g${n}">${L.DEVICES.map((d, i) => `<option value="${i}"${i === 1 ? ' selected' : ''}>${d.name}</option>`).join('')}</select></div>
          ${ctl(n, 'c11fit-b', 'bits per weight', BITS.length - 1, 0)}
          ${ctl(n, 'c11fit-c', 'context (tokens)', CTX.length - 1, 4)}
          ${ctl(n, 'c11fit-n', 'batch (sequences)', BATCH.length - 1, 0)}
          <label class="chk"><input type="checkbox" id="c11fit-k${n}"> KV cache in 8 bits</label>
        </div>
      </div>
      <div class="c11-j" style="margin-top:.5em"><div class="say" aria-live="polite"></div></div>`;
    const $ = s => el.querySelector(s), svg = $('svg'), say = $('.say');
    const S = { m: $(`#c11fit-m${n}`), g: $(`#c11fit-g${n}`), b: $(`#c11fit-b${n}`), c: $(`#c11fit-c${n}`), n: $(`#c11fit-n${n}`), k: $(`#c11fit-k${n}`) };
    function draw() {
      const m = L.MODELS[+S.m.value], d = L.DEVICES[+S.g.value], bits = BITS[+S.b.value], ctx = CTX[+S.c.value], B = BATCH[+S.n.value], kvb = S.k.checked ? 8 : 16;
      $(`#c11fit-bo${n}`).textContent = bits; $(`#c11fit-co${n}`).textContent = kfmt(ctx); $(`#c11fit-no${n}`).textContent = B;
      const w = L.weightBytes(m.P, bits), kv = L.kvBytes(m, ctx, B, kvb), tot = w + kv, mem = d.mem * GB, fits = tot <= mem;
      const read1 = w + L.kvBytes(m, ctx, 1, kvb) * B;                    // one decoding step reads the weights once and every sequence's cache
      const tokUser = L.tokBound(d.bw, read1), tokAll = tokUser * B;
      const top = Math.max(tot, mem) * 1.08, X = v => 20 + 520 * v / top, o = [];
      o.push(`<text class="ink" x="20" y="22" style="font-weight:700">Memory needed: ${fGB(tot)} GB</text><text class="sm" x="540" y="22" text-anchor="end">${m.name} at ${bits} bits · ${kfmt(ctx)} tokens × ${B}</text>`);
      o.push(`<g style="${pal('blue')}"><rect class="pd" x="20" y="34" width="${(X(w) - 20).toFixed(1)}" height="40" rx="3"/></g>`);
      o.push(`<g style="${pal('orange')}"><rect class="pd" x="${X(w).toFixed(1)}" y="34" width="${Math.max(0, X(tot) - X(w)).toFixed(1)}" height="40" rx="3"/></g>`);
      o.push(`<g style="${pal(fits ? 'green' : 'rose')}"><line class="ps" x1="${X(mem).toFixed(1)}" x2="${X(mem).toFixed(1)}" y1="28" y2="96" style="stroke-width:2.6;stroke-dasharray:6 3"/><text class="pt" x="${Math.min(538, X(mem) + 4).toFixed(1)}" y="${X(mem) > 430 ? 108 : 92}" text-anchor="${X(mem) > 430 ? 'end' : 'start'}" style="font-weight:700">${d.mem} GB on the chip: ${fits ? 'fits' : 'does not fit'}</text></g>`);
      o.push(`<g style="${pal('blue')}"><rect class="pd" x="20" y="120" width="12" height="12" rx="2"/><text class="pt" x="38" y="131" style="font-weight:700">weights ${fGB(w)} GB</text></g>`);
      o.push(`<g style="${pal('orange')}"><rect class="pd" x="200" y="120" width="12" height="12" rx="2"/><text class="pt" x="218" y="131" style="font-weight:700">KV cache ${fGB(kv)} GB</text></g>`);
      o.push(`<text class="sm" x="380" y="131">${(L.kvPerToken(m, kvb) / 1e3).toFixed(0)} kB per token</text>`);
      // speed: bytes read for one step and the bound
      o.push(`<line x1="20" x2="540" y1="152" y2="152" style="stroke:var(--line)"/>`);
      o.push(`<text class="ink" x="20" y="176" style="font-weight:700">Every decoding step reads ${fGB(read1)} GB from memory</text>`);
      o.push(`<text class="sm" x="20" y="196">at ${d.bw} GB/s: at most ${tokUser >= 100 ? tokUser.toFixed(0) : tokUser.toFixed(1)} steps per second, one token per sequence each step</text>`);
      const sp = Math.min(1, tokUser / 200);
      o.push(`<g style="${pal('teal')}"><rect class="pf" x="20" y="208" width="520" height="16" rx="8" style="stroke-width:1"/><rect class="pd" x="20" y="208" width="${(520 * sp).toFixed(1)}" height="16" rx="8"/></g>`);
      o.push(`<text class="sm" x="20" y="242">0</text><text class="sm" x="540" y="242" text-anchor="end">200 tokens/s per sequence</text>`);
      o.push(`<text class="ink" x="280" y="242" text-anchor="middle">${B > 1 ? `all ${B} together: ≤ ${tokAll.toFixed(0)} tokens/s` : ''}</text>`);
      svg.innerHTML = o.join('');
      const why = !fits ? (w > mem ? ' The weights alone are too big: use fewer bits or a smaller model.' : ' The KV cache tips it over: shorten the context, shrink the batch or store the cache in 8 bits.')
        : (kv > w ? ' The KV cache is now larger than the weights.' : '');
      say.innerHTML = `<b>${m.full}</b> needs ${fGB(w)} GB for its weights at ${bits} bits and ${fGB(kv)} GB of KV cache for ${B} × ${kfmt(ctx)} tokens. ${fits ? `It fits in ${d.mem} GB.` : `That is more than ${d.mem} GB.`}${why} The speed limit ignores computing time, so real speeds are lower.`;
    }
    Object.values(S).forEach(s => s.addEventListener('input', draw));
    draw();
    return { redraw: draw, onSlide: draw };
  };

  /* ====================================================================
     c11kv: decoding with and without a KV cache (animation)
     ==================================================================== */
  W.c11kv = function (el) {
    const n = ++uid, PROMPT = ['The', 'cat', 'sat', 'on'], GEN = ['the', 'mat', 'and', 'slept'], R = GEN.length, DT = 2.6;
    const p = PROMPT.length;
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'The KV cache')}</b><span class="mini">writing four tokens after a four-token prompt; each column is one token's key (K) and value (V), in every layer</span></div>
      <div class="bench-b c11-j c11-kvw">
        <div><svg viewBox="0 0 720 262" role="img" aria-labelledby="c11kv-d${n}"><desc id="c11kv-d${n}">Two rows of tokens. In the top row, without a cache, every step computes the keys and values of all tokens so far again. In the bottom row, with a cache, the stored keys and values are kept and only the new token's are computed. Counters add up the token positions computed.</desc></svg></div>
        <div class="panel">
          <div class="btns"><button class="btn primary" type="button" data-a="replay">Replay</button><button class="btn" type="button" data-a="step">Next step</button></div>
          <div class="say" aria-live="polite"></div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s), svg = $('svg'), say = $('.say');
    let t = (R + 1) * DT, raf = 0, t0 = 0, seen = null;
    const cw = 58, x0 = 146;
    function row(y, label, sub, cls, step, cached, count) {
      const P = [], toks = PROMPT.concat(GEN.slice(0, Math.max(0, step)));
      P.push(`<g style="${pal(cls)}"><text class="pt" x="10" y="${y + 6}" style="font-weight:700;font-size:13px">${label}</text></g><text class="sm" x="10" y="${y + 22}">${sub}</text>`);
      toks.forEach((w, i) => {
        const x = x0 + i * cw, isNew = step === 0 ? true : i === toks.length - 1, computed = cached ? isNew : true;
        P.push(`<g style="${pal(i < p ? 'slate' : 'gold')}"><rect class="pf" x="${x}" y="${y - 14}" width="${cw - 8}" height="22" rx="5"/><text class="ink" x="${x + (cw - 8) / 2}" y="${y + 1}" text-anchor="middle">${esc(w)}</text></g>`);
        ['K', 'V'].forEach((kv, j) => {
          const c = computed ? 'orange' : 'teal';
          P.push(`<g style="${pal(c)}"><rect class="${computed ? 'pd' : 'pf'}" x="${x + j * 27}" y="${y + 14}" width="${23}" height="40" rx="3"/><text x="${x + j * 27 + 11.5}" y="${y + 39}" text-anchor="middle" style="fill:${computed ? 'var(--surface)' : 'var(--ink)'};font-weight:700">${kv}</text></g>`);
        });
      });
      P.push(`<g style="${pal(cls)}"><text class="pt" x="712" y="${y + 30}" text-anchor="end" style="font-weight:700;font-size:15px">${count}</text></g><text class="sm" x="712" y="${y + 46}" text-anchor="end">positions so far</text>`);
      return P.join('');
    }
    function paint() {
      const tt = Math.max(0, t), s = Math.min(R, Math.floor(tt / DT));     // s = 0: the prompt (prefill); s = 1..4: decoding steps
      const kw = L.kvWork(p, s), wo = kw.without, wi = kw.with;
      const P = [];
      P.push(`<text class="sm" x="${x0}" y="14">${s === 0 ? 'prefill: the prompt goes through the model once' : `decoding step ${s} of ${R}: the newest token "${esc(GEN[s - 1])}" is the input`}</text>`);
      P.push(row(56, 'Without a cache', 'recompute everything', 'rose', s, false, wo));
      P.push(row(168, 'With a KV cache', 'store and reuse', 'teal', s, true, wi));
      P.push(`<g style="${pal('orange')}"><rect class="pd" x="${x0}" y="246" width="12" height="12" rx="2"/></g><text class="sm" x="${x0 + 18}" y="256">computed in this step</text>`);
      P.push(`<g style="${pal('teal')}"><rect class="pf" x="${x0 + 170}" y="246" width="12" height="12" rx="2"/></g><text class="sm" x="${x0 + 188}" y="256">read from the cache</text>`);
      svg.innerHTML = `<desc id="c11kv-d${n}">${esc(svg.querySelector('desc') ? svg.querySelector('desc').textContent : '')}</desc>` + P.join('');
      say.innerHTML = s === 0 ? `<b>Prefill.</b> Both runs compute the keys and values of the ${p} prompt tokens once.`
        : s < R ? `<b>Step ${s}.</b> Without a cache the model recomputes all ${p + s} positions; with the cache it computes only the newest token's key and value and reads the other ${p + s - 1}.`
          : `<b>After ${R} tokens:</b> ${wo} positions computed without a cache against ${wi} with it. The gap grows with the square of the length; the cache costs memory instead.`;
      return { wo, wi };
    }
    function stop() { if (raf) { cancelAnimationFrame(raf); raf = 0; } }
    const END = (R + 1) * DT;
    function frame(now) {
      if (!visible(svg)) { stop(); t = END; paint(); rearm(); return; }
      t = Math.max(0, (now - t0) / 1000); if (t >= END) { stop(); t = END; }
      paint(); if (raf) raf = requestAnimationFrame(frame);
    }
    function rearm() { seen && seen.disconnect(); seen = whenSeen(el, () => { if (!reduced()) play(); }); }
    function play() { stop(); if (reduced()) { t = END; paint(); return; } t = 0; t0 = performance.now(); paint(); raf = requestAnimationFrame(frame); }
    $('[data-a=replay]').addEventListener('click', play);
    $('[data-a=step]').addEventListener('click', () => {
      stop();
      const s = Math.min(R, Math.floor(t / DT));
      t = s >= R ? 0 : (s + 1) * DT + 0.001;
      paint();
    });
    paint();
    seen = whenSeen(el, () => { if (!reduced()) play(); });
    return { redraw() { if (!raf) paint(); }, onSlide() { if (!raf) paint(); }, destroy() { stop(); seen && seen.disconnect(); }, _paint: paint };
  };

  /* ====================================================================
     c11quant: quantize 96 weights
     ==================================================================== */
  W.c11quant = function (el) {
    const n = ++uid, BITS = [8, 6, 4, 3, 2], GROUPS = [96, 32, 8];
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Quantization')}</b><span class="mini">96 weights from a standard normal distribution, rounded to 2^b − 1 levels per group: s = max|w| / (2^(b−1) − 1), q = round(w / s)</span></div>
      <div class="bench-b c11-j c11-qu">
        <div><svg viewBox="0 0 560 262" role="img" aria-labelledby="c11qu-d${n}"><desc id="c11qu-d${n}">Top: each weight as a thin bar, with its quantized value as a dot. Bottom: the grid of values the quantized weights can take, over a histogram of the weights.</desc></svg></div>
        <div class="panel">
          ${ctl(n, 'c11qu-b', 'bits b', BITS.length - 1, 2)}
          ${ctl(n, 'c11qu-g', 'group size', GROUPS.length - 1, 0)}
          <label class="chk"><input type="checkbox" id="c11qu-o${n}"> one outlier (w = ${L.OUTV})</label>
          <div class="metrics"><div><span>rounded to 0</span><b class="m-z">–</b></div><div><span>error (RMS)</span><b class="m-e">–</b></div><div><span>bits per weight</span><b class="m-s">–</b></div></div>
        </div>
      </div>
      <div class="c11-j" style="margin-top:.5em"><div class="say" aria-live="polite"></div></div>`;
    const $ = s => el.querySelector(s), svg = $('svg'), say = $('.say');
    const S = { b: $(`#c11qu-b${n}`), g: $(`#c11qu-g${n}`), o: $(`#c11qu-o${n}`) };
    function draw() {
      const bits = BITS[+S.b.value], g = GROUPS[+S.g.value], out = S.o.checked;
      $(`#c11qu-bo${n}`).textContent = bits; $(`#c11qu-go${n}`).textContent = g === 96 ? 'all 96' : g;
      const w = out ? L.withOutlier() : L.WEIGHTS, r = L.quantize(w, bits, g);
      const normal = w.map((v, i) => i).filter(i => !(out && i === L.OUT));
      const zeros = normal.filter(i => r.q[i] === 0).length;
      const err = L.rmse(normal.map(i => w[i]), normal.map(i => r.deq[i]));
      const bpw = bits + 16 / g;                                            // one 16-bit scale per group
      const o = [], lim = out ? 8.4 : 3.2, Y = v => 64 - 52 * Math.max(-1, Math.min(1, v / lim)), X = i => 26 + i * 5.5;
      o.push(`<line x1="22" x2="556" y1="64" y2="64" style="stroke:var(--line)"/>`);
      if (g < 96) for (let a = g; a < 96; a += g) o.push(`<line x1="${X(a) - 2.75}" x2="${X(a) - 2.75}" y1="8" y2="120" style="stroke:var(--line);stroke-dasharray:3 3"/>`);
      w.forEach((v, i) => {
        const isOut = out && i === L.OUT, yv = Y(v), yq = Y(r.deq[i]);
        o.push(`<g style="${pal(isOut ? 'rose' : 'blue')}"><line class="ps" x1="${X(i)}" x2="${X(i)}" y1="64" y2="${yv.toFixed(1)}" style="stroke-width:2.2;opacity:.55"/></g>`);
        o.push(`<g style="${pal(r.q[i] === 0 && !isOut ? 'slate' : 'gold')}"><circle class="pd" cx="${X(i)}" cy="${yq.toFixed(1)}" r="2.4"/></g>`);
      });
      if (out) o.push(`<g style="${pal('rose')}"><text class="pt" x="${X(L.OUT) + 6}" y="12" style="font-weight:700">outlier</text></g>`);
      o.push(`<text class="sm" x="22" y="134">weights (bars) and their quantized values (dots; grey dots were rounded to 0)</text>`);
      // the grid of the first group over the histogram
      const s0 = r.scales[0], Xg = v => 280 + 250 * v / lim, base = 236;
      const hist = {}; w.forEach((v, i) => { if (out && i === L.OUT) return; const b = Math.floor(v / 0.25); hist[b] = (hist[b] || 0) + 1; });
      Object.keys(hist).forEach(b => {
        const x1 = Xg(+b * 0.25), x2 = Xg((+b + 1) * 0.25);
        o.push(`<g style="${pal('blue')}"><rect class="pf" x="${x1.toFixed(1)}" y="${(base - 6 * hist[b]).toFixed(1)}" width="${Math.max(0.5, x2 - x1 - 0.6).toFixed(1)}" height="${(6 * hist[b]).toFixed(1)}" style="stroke-width:.8"/></g>`);
      });
      let lv = 0;
      for (let k = -r.qmax; k <= r.qmax; k++) {
        const x = Xg(k * s0); if (x < 22 || x > 556) continue; lv++;
        o.push(`<g style="${pal('gold')}"><line class="ps" x1="${x.toFixed(1)}" x2="${x.toFixed(1)}" y1="150" y2="${base}" style="stroke-width:${k === 0 ? 2 : 1.2}"/></g>`);
      }
      o.push(`<line x1="22" x2="556" y1="${base}" y2="${base}" style="stroke:var(--ink-2)"/>`);
      [-lim, 0, lim].forEach(v => o.push(`<text class="sm" x="${Xg(v).toFixed(1)}" y="${base + 14}" text-anchor="middle">${+v.toFixed(1)}</text>`));
      o.push(`<g style="${pal('gold')}"><text class="pt" x="22" y="${base + 26}" style="font-weight:700">gold lines: the ${2 * r.qmax + 1} values a weight of the first group can take (step s = ${s0.toFixed(3)})</text></g>`);
      svg.innerHTML = o.join('');
      $('.m-z').textContent = `${zeros} of ${normal.length}`; $('.m-e').textContent = err.toFixed(3); $('.m-s').textContent = bpw.toFixed(2);
      say.innerHTML = out && g === 96 && bits <= 4
        ? `<b>The outlier sets the step for everyone:</b> s = ${L.OUTV} / ${r.qmax} = ${s0.toFixed(3)}, so ${zeros} of the ${normal.length} ordinary weights round to 0. Smaller groups confine the damage to the outlier's group.`
        : `<b>${bits} bits, ${g === 96 ? 'one scale for all 96 weights' : `one scale per ${g} weights`}:</b> the typical error is ${err.toFixed(3)} (the weights have a spread of about 1). The stored scales add ${(16 / g).toFixed(2)} bits per weight, so the file holds ${bpw.toFixed(2)} bits per weight, not ${bits}.`;
      return { zeros, err, bpw };
    }
    Object.values(S).forEach(s => s.addEventListener('input', draw));
    draw();
    return { redraw: draw, onSlide: draw, _draw: draw };
  };
})();
