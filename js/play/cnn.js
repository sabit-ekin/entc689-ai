/* Convolution lab (#play-cnn): paint an image, slide a kernel over it, build a small convolutional network,
   and watch gradient descent find a hidden kernel. Three views share one image:
     Convolve       the sliding window, stride, padding, dilation, bias, ReLU, the output-size formula
     CNN pipeline   conv → ReLU → pool → conv → pool with hand-set kernels; receptive fields through the stack
     Learn a kernel train a 3×3 kernel by gradient descent to reproduce a hidden one
   Every number in the Inspector comes from cnn-algo.js, the same functions that fill the pictures. */
(function () {
  'use strict';
  const A = window.PGA.cnn, T = PG.tex, F = PG.fmt, esc = PG.esc;
  const N = A.N;
  const KN = Object.keys(A.KERNELS);
  const K3 = KN.filter(k => A.KERNELS[k].k.length === 3 && k !== 'identity');
  const IMG_KEYS = A.IMAGES.map(x => x[0]);
  const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);
  const fk = v => String(+(+v).toFixed(4));
  const copyK = K => K.map(r => r.slice());
  const CH = ['red', 'green', 'blue'];

  function injectStyle() {
    if (document.getElementById('cnn-style')) return;
    const s = document.createElement('style'); s.id = 'cnn-style';
    s.textContent = [
      '.pg-stage.cn-conv{grid-template-rows:minmax(0,1fr) 10.6em}',
      '.cn-strip{display:grid;grid-template-columns:auto minmax(0,1fr);gap:.9em;align-items:stretch;min-width:0;height:10.6em;overflow:hidden}',
      '.cn-kbox{display:flex;flex-direction:column;gap:.25em;width:10.2em}',
      '.cn-kh{font:600 .72em var(--ui);color:var(--ink-2);line-height:1.25}',
      '.cn-kgrid{display:grid;gap:2px;width:8.6em;height:8.6em}',
      '.cn-kgrid input{width:100%;height:100%;min-width:0;box-sizing:border-box;text-align:center;border:1px solid var(--line);border-radius:4px;font:700 .82em var(--mono);color:var(--ink);background:var(--cbg,var(--surface));padding:0;cursor:ns-resize;touch-action:none}',
      '.cn-kgrid.k5 input{font-size:.64em}',
      '.cn-kgrid input:focus{cursor:text;outline:2px solid var(--p-purple);outline-offset:-1px}',
      '.cn-form{background:var(--sunk);border-radius:8px;padding:.55em .8em;font:400 .86em/1.45 var(--ui);color:var(--ink);overflow:auto;min-width:0}',
      '.cn-form b{font-weight:700}.cn-form .cn-eq{font:600 .98em var(--mono);color:var(--p-blue);overflow-wrap:anywhere}',
      '.cn-form .cn-sm{color:var(--ink-2);font-size:.92em}',
      '.cn-tag{display:inline-block;font:700 .78em var(--ui);padding:0 .4em;border-radius:4px;background:var(--c);color:var(--surface)}',
      '@media (max-width:760px){.pg-stage.cn-conv{grid-template-rows:auto auto}.cn-strip{grid-template-columns:1fr;height:auto}.cn-kbox{width:auto;align-items:center}}'
    ].join('');
    document.head.appendChild(s);
  }

  PG.register('cnn', function (body, api) {
    injectStyle();
    const P = api.params;
    const st = {
      mode: ['conv', 'net', 'learn'].includes(P.m) ? P.m : 'conv',
      img: IMG_KEYS.includes(P.img) ? P.img : 'd3', seed: +P.seed || 1,
      ker: KN.includes(P.k) || P.k === 'custom3' || P.k === 'custom5' ? P.k : 'sobelx',
      s: clamp(+P.s || 1, 1, 3), padMode: ['valid', 'same', 'full', 'custom'].includes(P.pad) ? P.pad : 'valid', pc: clamp(+P.p || 0, 0, 4),
      d: clamp(+P.d || 1, 1, 3), bias: P.b != null ? clamp(+P.b || 0, -2, 2) : 0, relu: P.relu === '1',
      gains: [1, 1, 1], tool: 'brush', brush: 1.4,
      bank: P.bank === '4' ? 4 : 6, npad: P.np === 'same' ? 'same' : 'valid', pool: P.pool === 'avg' ? 'avg' : 'max', psize: P.ps === '3' ? 3 : 2,
      lt: K3.includes(P.lt) ? P.lt : 'sobelx', lr: P.lr != null ? clamp(+P.lr || 0.25, 0.01, 1.5) : 0.25, beta: P.mom != null ? clamp(+P.mom || 0, 0, 0.95) : 0,
      limg: P.li === 'shapes' ? 'shapes' : 'noise', reveal: false, useBias: true, lseed: 5
    };
    if (P.g) { const g = String(P.g).split(',').map(Number); if (g.length === 3 && g.every(isFinite)) st.gains = g.map(v => clamp(v, -1, 1)); }
    st.K = initialKernel();
    function initialKernel() {
      if (st.ker === 'custom3' || st.ker === 'custom5') {
        const n = st.ker === 'custom3' ? 3 : 5, v = String(P.kv || '').split(',').map(Number);
        if (v.length === n * n && v.every(isFinite)) return Array.from({ length: n }, (_, r) => v.slice(r * n, r * n + n));
        return n === 3 ? copyK(A.KERNELS.sobelx.k) : embed(A.KERNELS.sobelx.k, 5);
      }
      return copyK(A.KERNELS[st.ker].k);
    }
    function embed(K, n) {
      const k = K.length, o = A.grid(n, n);
      if (k <= n) { const off = (n - k) >> 1; K.forEach((r, a) => r.forEach((v, b) => (o[a + off][b + off] = v))); }
      else { const off = (k - n) >> 1; for (let a = 0; a < n; a++) for (let b = 0; b < n; b++) o[a][b] = K[a + off][b + off]; }
      return o;
    }

    let img = A.makeImage(st.img, st.seed), pre = [[]], out = [[]], scan = { filled: 0, total: 0, on: false }, net = null, learn = null, insp = null;
    let diverged = false;

    /* ---------- layout and rail ---------- */
    const L = PG.layout(body);
    const gView = PG.ui.group(L.rail, 'View');
    PG.ui.seg(gView, { value: st.mode, options: [['conv', 'Convolve'], ['net', 'CNN pipeline'], ['learn', 'Learn a kernel']], onChange: v => setMode(v) });

    const gScan = PG.ui.group(L.rail, 'Sliding window');
    PG.ui.note(gScan, 'Play slides the kernel over the input and fills the output one pixel at a time.');
    const runScan = PG.runner(gScan, {
      step: () => {   // after a full pass, Play or Step starts a new pass
        if (!scan.on || scan.filled >= scan.total) { scan.on = true; scan.filled = 0; }
        scan.filled++;
        if (scan.filled >= scan.total) { scan.on = false; return false; }
        return true;
      },
      reset: () => { scan.on = true; scan.filled = 0; },
      toEnd: () => { scan.on = false; scan.filled = scan.total; },
      draw: () => { draw(); scanInfo(); refreshSoon(120); },
      done: () => { insp && insp.refresh(); },
      speeds: [['Slow', 0.12], ['Medium', 0.5], ['Fast', 3], ['Faster', 12]], speed: 1,
      visible: () => !!cvMain && cvMain.visible()
    });

    // image (shared by Convolve and the pipeline)
    const gImg = PG.ui.group(L.rail, 'Image');
    const selImg = PG.ui.select(gImg, { label: 'Picture', value: st.img, options: A.IMAGES, onChange: v => { st.img = v; img = A.makeImage(v, st.seed); syncRail(); changed(); } });
    PG.ui.buttons(gImg, [
      { label: 'Redraw by another hand', title: 'A new random slant and wobble (digits, letters, noise)', onClick: () => { st.seed++; img = A.makeImage(st.img, st.seed); changed(); } },
      { label: 'Clear', onClick: () => { img = { ch: img.ch.map(() => A.grid(N, N)), color: img.color }; changed(); } }
    ]);
    PG.ui.seg(gImg, { label: 'Pointer on the input', value: st.tool, options: [['brush', 'Brush', 'Paint white strokes'], ['erase', 'Eraser', 'Paint black'], ['inspect', 'Inspect', 'Click pixels to explain them']], onChange: v => { st.tool = v; } });
    PG.ui.slider(gImg, { label: 'Brush size', min: 0.6, max: 3, step: 0.2, value: st.brush, fmt: v => v.toFixed(1) + ' px', onInput: v => { st.brush = v; } });

    // Convolve: kernel and shape
    const gKer = PG.ui.group(L.rail, 'Kernel');
    const kerOpts = KN.map(k => [k, A.KERNELS[k].name]).concat([['custom3', 'Custom 3×3'], ['custom5', 'Custom 5×5']]);
    const selKer = PG.ui.select(gKer, { label: 'Kernel', value: st.ker, options: kerOpts, onChange: v => setKernel(v) });
    const kerNote = PG.ui.note(gKer, '');
    const sBias = PG.ui.slider(gKer, { label: 'Bias b', min: -2, max: 2, step: 0.05, value: st.bias, fmt: v => F(v, 2), onInput: v => { st.bias = v; changed(); } });
    PG.ui.check(gKer, { label: 'Rectified linear unit (ReLU) after the bias: max(0, ·)', value: st.relu, onChange: v => { st.relu = v; changed(); } });
    const gShape = PG.ui.group(L.rail, 'Stride, padding, dilation');
    PG.ui.slider(gShape, { label: 'Stride s', min: 1, max: 3, value: st.s, onInput: v => { st.s = v; changed(); } });
    const segPad = PG.ui.seg(gShape, { label: 'Padding', value: st.padMode, options: [['valid', 'Valid', 'No padding'], ['same', 'Same', 'p = ⌊d(k − 1)/2⌋'], ['full', 'Full', 'p = d(k − 1)'], ['custom', 'Custom', 'Choose p']], onChange: v => { st.padMode = v; changed(); } });
    PG.ui.slider(gShape, { label: 'Custom padding p', min: 0, max: 4, value: st.pc, onInput: v => { st.pc = v; if (st.padMode !== 'custom') { st.padMode = 'custom'; segPad.set('custom', true); } changed(); } });
    PG.ui.slider(gShape, { label: 'Dilation d', min: 1, max: 3, value: st.d, onInput: v => { st.d = v; changed(); } });
    const gGain = PG.ui.group(L.rail, 'Kernel per color channel');
    PG.ui.note(gGain, 'A color image has three channels. Each channel gets its own kernel (here: your kernel times a gain), and the three results are added.');
    const gainSl = CH.map((c, i) => PG.ui.slider(gGain, { label: `Gain on ${c}`, min: -1, max: 1, step: 0.1, value: st.gains[i], fmt: v => F(v, 1), onInput: v => { st.gains[i] = v; changed(); } }));
    const metConv = PG.ui.metrics(L.rail, ['Output', 'Products each', 'Largest |y|']);

    // pipeline
    const gNet = PG.ui.group(L.rail, 'Network');
    PG.ui.note(gNet, 'The kernels are set by hand (edge, spot and blur detectors), not trained, so you can read what each map means.');
    PG.ui.seg(gNet, { label: 'Kernels in the first layer', value: String(st.bank), options: [['4', '4'], ['6', '6']], onChange: v => { st.bank = +v; changed(); } });
    PG.ui.seg(gNet, { label: 'Padding of both conv layers', value: st.npad, options: [['valid', 'Valid (p = 0)'], ['same', 'Same (p = 1)']], onChange: v => { st.npad = v; changed(); } });
    PG.ui.seg(gNet, { label: 'Pooling', value: st.pool, options: [['max', 'Max'], ['avg', 'Average']], onChange: v => { st.pool = v; changed(); } });
    PG.ui.seg(gNet, { label: 'Pool window and stride', value: String(st.psize), options: [['2', '2×2, stride 2'], ['3', '3×3, stride 3']], onChange: v => { st.psize = +v; changed(); } });
    const metNet = PG.ui.metrics(L.rail, ['Final maps', 'Receptive field', 'Weights']);

    // learn
    const gLearn = PG.ui.group(L.rail, 'Hidden kernel');
    PG.ui.select(gLearn, { label: 'Kernel to discover', value: st.lt, options: K3.map(k => [k, A.KERNELS[k].name]), onChange: v => { st.lt = v; newLearn(); } });
    PG.ui.check(gLearn, { label: 'Reveal the hidden kernel', value: st.reveal, onChange: v => { st.reveal = v; learnInfo(); drawLearn(); insp && insp.refresh(); } });
    const gTrain = PG.ui.group(L.rail, 'Training');
    PG.ui.seg(gTrain, { label: 'Training images', value: st.limg, options: [['noise', 'Random noise'], ['shapes', 'Digits and letters']], onChange: v => { st.limg = v; newLearn(); } });
    PG.ui.slider(gTrain, { label: 'Learning rate η', min: -40, max: 4, step: 1, value: st.lr, map: v => +Math.pow(10, v / 20).toPrecision(2), unmap: v => Math.round(Math.log10(v) * 20), fmt: v => String(v), onInput: v => { st.lr = v; if (learn) learn.lr = v; saveSoon(); insp && insp.refresh(); } });
    PG.ui.slider(gTrain, { label: 'Momentum β', min: 0, max: 0.95, step: 0.05, value: st.beta, fmt: v => v.toFixed(2), onInput: v => { st.beta = v; if (learn) learn.beta = v; saveSoon(); insp && insp.refresh(); } });
    PG.ui.check(gTrain, { label: 'Learn a bias too', value: st.useBias, onChange: v => { st.useBias = v; newLearn(); } });
    PG.ui.buttons(gTrain, [{ label: 'New random start', onClick: () => { st.lseed++; newLearn(); } }]);
    const runLearn = PG.runner(gTrain, {
      step: () => {
        if (!learn || diverged) return false;
        const Lc = A.learnStep(learn);
        if (!isFinite(Lc) || Lc > 1e8) { diverged = true; return false; }
        return learn.step < 4000;
      },
      reset: () => newLearn(true),
      toEnd: () => { for (let i = 0; i < 400 && learn && !diverged; i++) { const Lc = A.learnStep(learn); if (!isFinite(Lc) || Lc > 1e8) diverged = true; } },
      draw: () => { drawLearn(); learnInfo(); refreshSoon(350); },
      done: () => { learnInfo(); insp && insp.refresh(); },
      speeds: [['Slow', 0.25], ['Normal', 1], ['Fast', 6]], speed: 1,
      visible: () => !!cvMain && cvMain.visible()
    });
    const metLearn = PG.ui.metrics(L.rail, ['Step', 'Loss', 'Max |w − w*|']);
    const learnNote = PG.ui.note(L.rail, '');

    function syncRail() {
      const m = st.mode;
      gImg.hidden = m === 'learn';
      gKer.hidden = gShape.hidden = gScan.hidden = metConv.el.hidden = m !== 'conv';
      gGain.hidden = m !== 'conv' || !img.color;
      gNet.hidden = metNet.el.hidden = m !== 'net';
      gLearn.hidden = gTrain.hidden = metLearn.el.hidden = learnNote.hidden = m !== 'learn';
      kerNote.textContent = A.KERNELS[st.ker] ? 'This kernel ' + A.KERNELS[st.ker].what + '.' : 'Your own numbers: drag a weight up or down under the picture, or click it and type.';
    }

    /* ---------- state changes ---------- */
    let saveT = 0;
    const saveSoon = () => { clearTimeout(saveT); saveT = setTimeout(save, 200); };
    function save() {
      const o = { m: st.mode, img: st.img, seed: st.seed > 1 ? st.seed : '' };
      if (st.mode === 'conv') Object.assign(o, { k: st.ker, kv: st.ker.startsWith('custom') ? st.K.flat().map(fk).join(',') : '', s: st.s, pad: st.padMode, p: st.padMode === 'custom' ? st.pc : '', d: st.d, b: st.bias || '', relu: st.relu ? 1 : '', g: img.color && st.gains.some(v => v !== 1) ? st.gains.join(',') : '' });
      if (st.mode === 'net') Object.assign(o, { bank: st.bank, np: st.npad, pool: st.pool, ps: st.psize });
      if (st.mode === 'learn') Object.assign(o, { img: '', seed: '', lt: st.lt, lr: st.lr, mom: st.beta || '', li: st.limg });
      api.save(o);
    }
    function setMode(v) {
      runScan.stop(); runLearn.stop();
      st.mode = v; insp.pin(null); buildStage(); syncRail();
      if (v === 'learn' && !learn) newLearn();
      changed();
    }
    function setKernel(v) {
      const prev = st.K;
      st.ker = v;
      if (v === 'custom3') st.K = prev.length === 3 ? copyK(prev) : embed(prev, 3);
      else if (v === 'custom5') st.K = prev.length === 5 ? copyK(prev) : embed(prev, 5);
      else st.K = copyK(A.KERNELS[v].k);
      buildKernelEditor(); syncRail(); changed();
    }
    function kernelEdited() {
      if (!st.ker.startsWith('custom')) { st.ker = 'custom' + st.K.length; selKer.set(st.ker, true); syncRail(); }
      changed();
    }
    const curPad = () => A.padAmount(st.padMode, st.K.length, st.d, st.pc);
    const kOpts = () => ({ stride: st.s, pad: curPad(), dilation: st.d, bias: st.bias });
    const chanK = () => img.ch.map((_, c) => st.K.map(r => r.map(v => v * st.gains[c])));
    function compute() {
      if (st.mode === 'conv') {
        const o = kOpts();
        pre = img.color ? A.conv2dMulti(img.ch, chanK(), o) : A.conv2d(img.ch[0], st.K, o);
        out = st.relu ? A.relu2d(pre) : pre;
        const total = out.length * (out.length ? out[0].length : 0);
        scan.total = total; scan.filled = scan.on ? Math.min(scan.filled, total) : total;
        if (scan.filled >= total) scan.on = false;
      } else if (st.mode === 'net') {
        net = A.pipeline(A.gray(img), { bank: st.bank, pad: st.npad, pool: st.pool, psize: st.psize });
      }
    }
    function changed() {
      if (st.mode === 'conv' && scan.on) { runScan.stop(); scan.on = false; }
      compute(); save(); updateStrip(); metrics(); draw(); insp && insp.refresh();
    }
    function metrics() {
      if (st.mode === 'conv') {
        const mh = out.length, mw = mh ? out[0].length : 0, k = st.K.length;
        metConv.set(mh ? `${mh}×${mw}` : 'empty', String(k * k * img.ch.length), mh ? F(A.absMax(out), 2) : '–');
        scanInfo();
      } else if (st.mode === 'net' && net) {
        const last = net.stages[net.stages.length - 1], sz = last.maps[0].length;
        metNet.set(sz ? `${last.maps.length}×${sz}×${sz}` : 'empty', `${A.rfSize(A.layersTo(net, net.stages.length - 1))} px`, String(net.cfg.nb * 9 + net.b2.length * (net.cfg.nb * 9 + 1)));
      }
    }
    function scanInfo() { runScan.info(scan.on ? `pixel ${scan.filled} of ${scan.total}` : `${scan.total} pixels`); }
    function newLearn(keepRunning) {
      if (!keepRunning) runLearn.stop();
      diverged = false;
      learn = A.learnInit({ target: A.KERNELS[st.lt].k, images: st.limg, lr: st.lr, beta: st.beta, useBias: st.useBias, seed: st.lseed, n: 6, size: 14 });
      learn.hist.push(A.lossGrad(learn.X, learn.Y, learn.W, learn.b).L);
      save(); learnInfo(); drawLearn(); insp && insp.refresh();
    }
    function learnInfo() {
      if (!learn) return;
      let md = 0; for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) md = Math.max(md, Math.abs(learn.W[a][b] - learn.T[a][b]));
      metLearn.set(String(learn.step), F(learn.hist[learn.hist.length - 1], 3), st.reveal ? F(md, 3) : 'hidden');
      runLearn.info(`step ${learn.step}`);
      learnNote.textContent = diverged ? 'The loss blew up: the learning rate is too large for these images. Lower η (or add momentum with a smaller η) and press Reset.'
        : learn.step === 0 ? 'Press Play: each step computes the gradient on all six training images and moves the nine weights downhill.'
        : md < 1e-3 ? `Found it: every weight is within 0.001 of the hidden kernel after ${learn.step} steps.` : '';
    }
    let rT = 0;
    const refreshSoon = ms => { if (!rT) rT = setTimeout(() => { rT = 0; insp && insp.refresh(); }, ms || 150); };

    /* ---------- stage ---------- */
    let cvMain = null, strip = null, kInputs = [], offPtr = null;
    function buildStage() {
      if (offPtr) { offPtr(); offPtr = null; }
      L.stage.innerHTML = ''; L.stage.className = 'pg-stage cn-' + st.mode; strip = null;
      const labels = { conv: 'The input image with the kernel window, and the output feature map', net: 'A small convolutional network: input, two conv layers with ReLU and pooling, with every feature map', learn: 'Gradient descent learning a 3 by 3 kernel: the kernels, the loss curve and the training images' };
      cvMain = PG.canvas(L.stage, { label: labels[st.mode], drag: st.mode !== 'learn' });
      if (st.mode === 'conv') {
        strip = PG.el(L.stage, 'div', 'cn-strip');
        strip.innerHTML = '<div class="cn-kbox"><div class="cn-kh"></div><div class="cn-kgrid"></div></div><div class="cn-form" aria-live="polite"></div>';
        buildKernelEditor();
      }
      offPtr = st.mode === 'conv' ? attachConv() : st.mode === 'net' ? attachNet() : attachLearn();
    }
    function kcol(v, vmax) {
      const C = PG.col(), t = vmax > 0 ? clamp(v / vmax, -1, 1) : 0;
      return t >= 0 ? PG.mix(C.surface, C.blue, 0.75 * t) : PG.mix(C.surface, C.orange, -0.75 * t);
    }
    function buildKernelEditor() {
      if (!strip) return;
      const k = st.K.length, g = strip.querySelector('.cn-kgrid');
      strip.querySelector('.cn-kh').textContent = `Kernel ${k}×${k}: drag a number up or down, or click and type`;
      g.className = 'cn-kgrid' + (k === 5 ? ' k5' : ''); g.style.gridTemplateColumns = `repeat(${k},1fr)`;
      g.setAttribute('role', 'group'); g.setAttribute('aria-label', `Kernel weights, ${k} by ${k}`);
      g.innerHTML = ''; kInputs = [];
      for (let a = 0; a < k; a++) for (let b = 0; b < k; b++) {
        const inp = document.createElement('input'); inp.type = 'text'; inp.inputMode = 'decimal'; inp.id = PG.id('cnk');
        inp.setAttribute('aria-label', `Weight in row ${a + 1}, column ${b + 1}`);
        g.appendChild(inp); kInputs.push(inp);
        let y0 = 0, v0 = 0, down = false, moved = false;
        inp.addEventListener('pointerdown', e => { if (document.activeElement === inp) return; down = true; moved = false; y0 = e.clientY; v0 = st.K[a][b]; try { inp.setPointerCapture(e.pointerId); } catch (_) { /* ignore */ } });
        inp.addEventListener('pointermove', e => {
          if (!down) return;
          const dy = y0 - e.clientY;
          if (!moved && Math.abs(dy) > 3) { moved = true; inp.blur(); }
          if (moved) { e.preventDefault(); const step = k === 5 ? 0.02 : 0.1; st.K[a][b] = +(v0 + Math.round(dy / 5) * step).toFixed(4); paintKernel(); kernelEdited(); }
        });
        const end = e => { if (!down) return; down = false; if (moved) { e.preventDefault(); insp.pin({ kind: 'kw', id: `${a},${b}`, a, b }); } };
        inp.addEventListener('pointerup', end); inp.addEventListener('pointercancel', () => (down = false));
        inp.addEventListener('input', () => { const v = parseFloat(inp.value.replace('−', '-')); if (isFinite(v)) { st.K[a][b] = v; paintKernel(true); kernelEdited(); } });
        inp.addEventListener('blur', () => paintKernel());
        inp.addEventListener('focus', () => insp.pin({ kind: 'kw', id: `${a},${b}`, a, b }));
        inp.addEventListener('pointerenter', () => { insp.hover({ kind: 'kw', id: `${a},${b}`, a, b }); drawSoon(); });
        inp.addEventListener('pointerleave', () => { insp.hover(null); drawSoon(); });
      }
      paintKernel();
    }
    function paintKernel(keepFocused) {
      const k = st.K.length, vmax = Math.max(1e-9, ...st.K.flat().map(Math.abs));
      kInputs.forEach((inp, idx) => {
        const v = st.K[Math.floor(idx / k)][idx % k];
        if (!(keepFocused && document.activeElement === inp)) inp.value = fk(v);
        inp.style.setProperty('--cbg', kcol(v, vmax));
      });
    }
    function updateStrip() {
      if (!strip) return;
      const n = N, k = st.K.length, p = curPad(), d = st.d, s = st.s, m = A.outSize(n, k, s, p, d), span = d * (k - 1) + 1;
      const pm = { valid: 'valid: no padding', same: `same: ⌊d(k − 1)/2⌋ = ⌊${d}·${k - 1}/2⌋`, full: `full: d(k − 1) = ${d}·${k - 1}`, custom: 'custom' }[st.padMode];
      strip.querySelector('.cn-form').innerHTML =
        `<div><b>Output size</b> (rows, and the same for columns)</div>`
        + `<div class="cn-eq">⌊(n + 2p − d(k − 1) − 1) / s⌋ + 1</div>`
        + `<div class="cn-eq">= ⌊(${n} + 2·${p} − ${d}·(${k} − 1) − 1) / ${s}⌋ + 1 = ⌊${n + 2 * p - d * (k - 1) - 1} / ${s}⌋ + 1 = ${m}</div>`
        + `<div class="cn-sm">n = ${n} input pixels · k = ${k} · padding p = ${p} (${pm}) · dilation d = ${d}, so the window spans ${span} pixels · stride s = ${s}</div>`
        + `<div class="cn-sm">${m ? `${m * m} outputs × ${k * k * img.ch.length} products each = ${(m * m * k * k * img.ch.length).toLocaleString('en-US')} multiplications` : 'The window is wider than the padded image: there is no output.'}</div>`;
    }

    /* ---------- colors ---------- */
    function pal() {
      const C = PG.col();
      return { C, s: PG.rgb(C.surface), ink: PG.rgb(C.ink), pos: PG.rgb(C.blue), neg: PG.rgb(C.orange), P: C.P.map(PG.rgb) };
    }
    // colors as [r, g, b] (for image data); css() turns one into a fill style
    const lerp = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
    const css = v => `rgb(${Math.round(v[0])},${Math.round(v[1])},${Math.round(v[2])})`;
    const grayC = (v, pl) => lerp(pl.s, pl.ink, clamp(v, 0, 1));
    const divC = (v, vmax, pl) => { const t = vmax > 0 ? clamp(v / vmax, -1, 1) : 0; return t >= 0 ? lerp(pl.s, pl.pos, t) : lerp(pl.s, pl.neg, -t); };
    const posC = (v, vmax, rgb, pl) => lerp(pl.s, rgb, vmax > 0 ? clamp(v / vmax, 0, 1) : 0);
    const rgbC = (img2, r, c) => img2.ch.map(ch => 255 * clamp(ch[r][c], 0, 1));
    // paint a map pixel by pixel into an offscreen image, then scale it up without smoothing (fast and crisp)
    const offC = document.createElement('canvas');
    function drawMap(ctx, m, x0, y0, cs, col) {
      const h = m.length, w = h ? m[0].length : 0;
      if (!w || cs <= 0) return;
      offC.width = w; offC.height = h;
      const oc = offC.getContext('2d'), im = oc.createImageData(w, h), d = im.data;
      for (let r = 0; r < h; r++) for (let c = 0; c < w; c++) { const v = col(m[r][c], r, c), k = 4 * (r * w + c); d[k] = v[0]; d[k + 1] = v[1]; d[k + 2] = v[2]; d[k + 3] = 255; }
      oc.putImageData(im, 0, 0);
      ctx.save(); ctx.imageSmoothingEnabled = false; ctx.drawImage(offC, 0, 0, w, h, x0, y0, w * cs, h * cs); ctx.restore();
    }

    /* ---------- painting ---------- */
    function paintAt(fr, fc) {
      const R = st.brush, ers = st.tool === 'erase';
      for (let r = Math.floor(fr - R - 1); r <= Math.ceil(fr + R + 1); r++) for (let c = Math.floor(fc - R - 1); c <= Math.ceil(fc + R + 1); c++) {
        if (r < 0 || r >= N || c < 0 || c >= N) continue;
        const a = clamp(R + 0.5 - Math.hypot(r + 0.5 - fr, c + 0.5 - fc), 0, 1);
        if (a <= 0) continue;
        img.ch.forEach(ch => { ch[r][c] = ers ? Math.min(ch[r][c], 1 - a) : Math.max(ch[r][c], a); });
      }
    }
    let lastPaint = null, paintRaf = 0;
    function strokeTo(fr, fc) {
      if (lastPaint) { const dd = Math.hypot(fr - lastPaint[0], fc - lastPaint[1]), n = Math.max(1, Math.ceil(dd / 0.4)); for (let t = 1; t <= n; t++) paintAt(lastPaint[0] + (fr - lastPaint[0]) * t / n, lastPaint[1] + (fc - lastPaint[1]) * t / n); }
      else paintAt(fr, fc);
      lastPaint = [fr, fc];
      cancelAnimationFrame(paintRaf); paintRaf = requestAnimationFrame(() => { compute(); metrics(); draw(); refreshSoon(150); });
    }
    function endStroke() { if (lastPaint) { lastPaint = null; save(); } }

    /* ---------- Convolve view ---------- */
    function convGeo(w, h) {
      const p = curPad(), np = N + 2 * p, mh = out.length, mw = mh ? out[0].length : 0;
      const top = 30, bot = 34, gap = 44, side = w >= h * 1.05;
      let cs = side ? Math.min((w - 24 - gap) / (np + Math.max(mw, 1)), (h - top - bot) / Math.max(np, mh, 1)) : Math.min((w - 20) / Math.max(np, mw, 1), (h - 2 * top - bot) / (np + Math.max(mh, 1)));
      cs = clamp(cs, 1.5, 22);
      let ix, iy, ox, oy;
      if (side) { const tw = (np + mw) * cs + gap; ix = (w - tw) / 2; ox = ix + np * cs + gap; iy = top + (h - top - bot - np * cs) / 2; oy = top + (h - top - bot - mh * cs) / 2; }
      else { const th = top + np * cs + top + mh * cs; const y0 = Math.max(0, (h - bot - th) / 2); iy = y0 + top; oy = iy + np * cs + top; ix = (w - np * cs) / 2; ox = (w - mw * cs) / 2; }
      return { cs, p, np, mh, mw, ix, iy, ox, oy, side };
    }
    // the output pixel whose window is shown: the selected one, else the scan position
    let lastOut = null;
    const okOut = q => q && q[0] < out.length && q[1] < (out[0] || []).length;
    function focusOut() {
      const s = insp && insp.active();
      if (s && s.kind === 'out' && okOut([s.i, s.j])) return (lastOut = [s.i, s.j]);
      if (scan.on && scan.filled > 0) { const mw = out[0].length, q = scan.filled - 1; return [Math.floor(q / mw), q % mw]; }
      if (s && s.kind === 'kw' && out.length) return okOut(lastOut) ? lastOut : [out.length >> 1, out[0].length >> 1];
      return null;
    }
    function drawConv() {
      const f = cvMain.fit(), ctx = f.ctx, w = f.w, h = f.h, pl = pal(), C = pl.C, g = convGeo(w, h), { cs, p, np, ix, iy, ox, oy, mh, mw } = g;
      ctx.fillStyle = C.surface; ctx.fillRect(0, 0, w, h);
      // input with its padding ring
      ctx.fillStyle = C.sunk; ctx.fillRect(ix, iy, np * cs, np * cs);
      if (p && cs >= 9) { for (let r = -p; r < N + p; r++) for (let c = -p; c < N + p; c++) if (r < 0 || c < 0 || r >= N || c >= N) PG.text(ctx, '0', ix + (c + p + 0.5) * cs, iy + (r + p + 0.5) * cs, { C, size: Math.min(10, cs * 0.6), align: 'center', color: PG.rgba(C.ink2, 0.6) }); }
      drawMap(ctx, img.ch[0], ix + p * cs, iy + p * cs, cs, img.color ? (v, r, c) => rgbC(img, r, c) : v => grayC(v, pl));
      if (cs >= 7) {
        ctx.strokeStyle = PG.rgba(C.line, 0.55); ctx.lineWidth = 0.5; ctx.beginPath();
        for (let t = 0; t <= np; t++) { ctx.moveTo(ix + t * cs, iy); ctx.lineTo(ix + t * cs, iy + np * cs); ctx.moveTo(ix, iy + t * cs); ctx.lineTo(ix + np * cs, iy + t * cs); }
        ctx.stroke();
      }
      ctx.strokeStyle = C.ink2; ctx.lineWidth = 1.2; ctx.strokeRect(ix + p * cs, iy + p * cs, N * cs, N * cs);
      if (p) { ctx.setLineDash([4, 3]); ctx.strokeStyle = C.slate; ctx.strokeRect(ix, iy, np * cs, np * cs); ctx.setLineDash([]); }
      PG.text(ctx, `Input ${N}×${N}${img.color ? '×3' : ''}${p ? ` · zero padding p = ${p} → ${np}×${np}` : ''}`, ix, iy - 12, { C, bold: true, size: 12 });
      // output
      const vmax = A.absMax(out) || 1, filled = scan.on ? scan.filled : mh * mw;
      PG.text(ctx, mh ? `Output ${mh}×${mw}${st.relu ? ' (after ReLU)' : ''}` : 'No output', ox, oy - 12, { C, bold: true, size: 12 });
      if (mh) {
        const sk = PG.rgb(C.sunk);
        drawMap(ctx, out, ox, oy, cs, (v, i, j) => (i * mw + j < filled ? divC(v, vmax, pl) : sk));
        ctx.strokeStyle = C.ink2; ctx.lineWidth = 1.2; ctx.strokeRect(ox, oy, mw * cs, mh * cs);
        // legend
        const lx = ox, ly = Math.min(h - 14, oy + mh * cs + 16), lw2 = Math.min(140, Math.max(90, mw * cs));
        for (let t = 0; t < 40; t++) { ctx.fillStyle = css(divC(-vmax + 2 * vmax * t / 39, vmax, pl)); ctx.fillRect(lx + lw2 * t / 40, ly - 4, lw2 / 40 + 0.5, 8); }
        PG.text(ctx, F(-vmax, 2), lx, ly + 12, { C, size: 10, color: C.ink2 });
        PG.text(ctx, F(vmax, 2), lx + lw2, ly + 12, { C, size: 10, color: C.ink2, align: 'right' });
      } else PG.text(ctx, 'The window does not fit.', ox, oy + 10, { C, size: 12, color: C.ink2 });
      // selection overlays
      const sel = insp && insp.active(), fo = focusOut(), k = st.K.length, d = st.d, s = st.s;
      const hv = insp && insp.hovered, kwSel = hv && hv.kind === 'kw' ? hv : sel && sel.kind === 'kw' ? sel : null;   // a hovered kernel weight shows even when an output is pinned
      if (fo) {
        const [i, j] = fo, P2 = PG.rgba(C.purple, 0.28);
        for (let a = 0; a < k; a++) for (let b = 0; b < k; b++) {
          const r = i * s + a * d - p, c = j * s + b * d - p, x = ix + (c + p) * cs, y = iy + (r + p) * cs;
          ctx.fillStyle = P2; ctx.fillRect(x, y, cs, cs); ctx.strokeStyle = C.purple; ctx.lineWidth = 1; ctx.strokeRect(x + 0.5, y + 0.5, cs - 1, cs - 1);
          if (kwSel && kwSel.a === a && kwSel.b === b) { ctx.strokeStyle = C.gold; ctx.lineWidth = 2.5; ctx.strokeRect(x - 1, y - 1, cs + 2, cs + 2); }
        }
        const x0 = ix + (j * s) * cs, y0 = iy + (i * s) * cs, ext = (d * (k - 1) + 1) * cs, qx = ox + j * cs, qy = oy + i * cs;
        ctx.strokeStyle = C.purple; ctx.lineWidth = 2.2; ctx.strokeRect(x0, y0, ext, ext);
        ctx.strokeStyle = PG.rgba(C.purple, 0.45); ctx.lineWidth = 1.2; ctx.beginPath();
        ctx.moveTo(x0 + ext, y0); ctx.lineTo(qx, qy); ctx.moveTo(x0 + ext, y0 + ext); ctx.lineTo(qx, qy + cs); ctx.moveTo(x0, y0); ctx.lineTo(qx, qy); ctx.moveTo(x0, y0 + ext); ctx.lineTo(qx, qy + cs); ctx.stroke();
        ctx.strokeStyle = C.purple; ctx.lineWidth = 2.4; ctx.strokeRect(qx - 1, qy - 1, cs + 2, cs + 2);
      }
      if (sel && sel.kind === 'in') {
        const x = ix + (sel.c + p) * cs, y = iy + (sel.r + p) * cs;
        ctx.strokeStyle = C.gold; ctx.lineWidth = 2.5; ctx.strokeRect(x - 1, y - 1, cs + 2, cs + 2);
        usersOf(sel.r, sel.c).forEach(u => { ctx.strokeStyle = C.gold; ctx.lineWidth = 2; ctx.strokeRect(ox + u.j * cs, oy + u.i * cs, cs, cs); });
      }
    }
    // the outputs whose window covers input pixel (r, c), with the weight that meets it
    function usersOf(r, c) {
      const k = st.K.length, p = curPad(), s = st.s, d = st.d, mh = out.length, mw = mh ? out[0].length : 0, res = [];
      for (let a = 0; a < k; a++) for (let b = 0; b < k; b++) {
        const ni = r + p - a * d, nj = c + p - b * d;
        if (ni < 0 || nj < 0 || ni % s || nj % s) continue;
        const i = ni / s, j = nj / s;
        if (i < mh && j < mw) res.push({ i, j, a, b, w: st.K[a][b] });
      }
      return res;
    }
    function attachConv() {
      const el = cvMain.el;
      const hit = pt => {
        const r0 = cvMain.el.getBoundingClientRect(), g = convGeo(r0.width, r0.height), { cs, p, np, ix, iy, ox, oy, mh, mw } = g;
        if (pt.x >= ix && pt.x < ix + np * cs && pt.y >= iy && pt.y < iy + np * cs) { const c = Math.floor((pt.x - ix) / cs) - p, r = Math.floor((pt.y - iy) / cs) - p; return { kind: 'in', id: `${r},${c}`, r, c, fr: (pt.y - iy) / cs - p, fc: (pt.x - ix) / cs - p }; }
        if (pt.x >= ox && pt.x < ox + mw * cs && pt.y >= oy && pt.y < oy + mh * cs) { const i = Math.floor((pt.y - oy) / cs), j = Math.floor((pt.x - ox) / cs); return { kind: 'out', id: `${i},${j}`, i, j }; }
        return null;
      };
      const strip2 = h => (h ? { kind: h.kind, id: h.id, r: h.r, c: h.c, i: h.i, j: h.j } : null);
      const off = PG.pointer(el, {
        down: pt => { const h = hit(pt); if (!h || h.kind !== 'in' || st.tool === 'inspect' || h.r < 0 || h.c < 0 || h.r >= N || h.c >= N) return false; if (scan.on) { runScan.stop(); scan.on = false; } strokeTo(h.fr, h.fc); return true; },
        drag: pt => { const h = hit(pt); if (h && h.kind === 'in') strokeTo(clamp(h.fr, 0, N - 0.01), clamp(h.fc, 0, N - 0.01)); },
        up: () => endStroke(),
        click: pt => { const h = hit(pt); if (!h) return; if (h.kind === 'in' && st.tool !== 'inspect') return; insp.toggle(strip2(h)); draw(); },
        hover: pt => { const h = hit(pt); insp.hover(strip2(h)); el.style.cursor = h && h.kind === 'in' && st.tool !== 'inspect' ? 'crosshair' : h ? 'pointer' : 'default'; drawSoon(); },
        leave: () => { insp.hover(null); drawSoon(); }
      });
      const key = e => {
        const s = insp.pinned, dd = { ArrowLeft: [0, -1], ArrowRight: [0, 1], ArrowUp: [-1, 0], ArrowDown: [1, 0] }[e.key];
        const mh = out.length, mw = mh ? out[0].length : 0; if (!mh) return;
        if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); const i = mh >> 1, j = mw >> 1; insp.pin({ kind: 'out', id: `${i},${j}`, i, j }); draw(); }
        else if (dd) { e.preventDefault(); const i0 = s && s.kind === 'out' ? s.i : 0, j0 = s && s.kind === 'out' ? s.j : 0, i = clamp(i0 + dd[0], 0, mh - 1), j = clamp(j0 + dd[1], 0, mw - 1); insp.pin({ kind: 'out', id: `${i},${j}`, i, j }); draw(); }
      };
      el.addEventListener('keydown', key);
      return () => { off(); el.removeEventListener('keydown', key); };
    }

    /* ---------- CNN pipeline view ---------- */
    function netGeo(w, h) {
      const S = net.stages, units = S.map((s, t) => (t === 0 ? 1.7 : 1)), U = units.reduce((a, b) => a + b, 0), gap = 12, colW = (w - 16 - gap * (S.length - 1)) / U;
      const top = 34, bot = 28, cols = []; let x = 8;
      S.forEach((s, t) => {
        const cw = colW * units[t], n = s.maps.length, mg = 6, avail = h - top - bot;
        const ts = Math.max(8, Math.min(cw - 6, (avail - mg * (n - 1)) / n)), y0 = top + (avail - (n * ts + (n - 1) * mg)) / 2;
        const maps = s.maps.map((m, c) => ({ x: x + (cw - ts) / 2, y: y0 + c * (ts + mg), ts, cs: m.length ? ts / m.length : 0 }));
        cols.push({ x, cw, maps }); x += cw + gap;
      });
      return { cols, top, bot };
    }
    function stageScale(s) { let m = 0; for (const mp of s.maps) m = Math.max(m, A.absMax(mp)); return m || 1; }
    function drawNet() {
      const f = cvMain.fit(), ctx = f.ctx, w = f.w, h = f.h, pl = pal(), C = pl.C;
      ctx.fillStyle = C.surface; ctx.fillRect(0, 0, w, h);
      if (!net) return;
      const g = netGeo(w, h), sel = insp && insp.active();
      net.stages.forEach((s, t) => {
        const col = g.cols[t], vmax = stageScale(s);
        PG.text(ctx, s.name, col.x + col.cw / 2, 14, { C, bold: true, size: 12, align: 'center', color: sel && sel.kind === 'stage' && sel.s === t ? C.purple : C.ink });
        const m0 = s.maps[0], sz = m0.length;
        PG.text(ctx, sz ? `${s.maps.length}×${sz}×${sz}` : 'empty', col.x + col.cw / 2, h - 12, { C, size: 11, align: 'center', mono: true, color: C.ink2 });
        s.maps.forEach((m, c) => {
          const r = col.maps[c];
          if (!m.length) { ctx.strokeStyle = C.line; ctx.strokeRect(r.x, r.y, r.ts, r.ts); return; }
          const colf = s.kind === 'input' ? v => grayC(v, pl) : s.kind === 'conv' ? v => divC(v, vmax, pl) : v => posC(v, vmax, pl.P[c % 8], pl);
          drawMap(ctx, m, r.x, r.y, r.cs, colf);
          ctx.strokeStyle = C.line; ctx.lineWidth = 1; ctx.strokeRect(r.x, r.y, r.ts, r.ts);
          if (t > 0) { ctx.fillStyle = C.P[c % 8]; ctx.fillRect(r.x - 4, r.y, 3, r.ts); }
        });
        if (t < net.stages.length - 1) { const x1 = col.x + col.cw + 1, x2 = g.cols[t + 1].x - 1, ym = g.top + (h - g.top - g.bot) / 2; if (x2 - x1 > 6) PG.arrow(ctx, x1, ym, x2, ym, { color: PG.rgba(C.ink2, 0.6), lw: 1.4, head: 5 }); }
      });
      // receptive field of the selected pixel, on every earlier map that feeds it
      if (sel && sel.kind === 'px' && validPx(sel)) {
        const fed = A.feeders(net, sel.s, sel.ch);
        for (let t = 0; t < sel.s; t++) {
          const box = A.rfBox(net.stages.slice(t + 1, sel.s + 1).map(s => s.layer), sel.i, sel.j);
          fed[t].forEach(c => {
            const r = g.cols[t].maps[c], m = net.stages[t].maps[c]; if (!m.length) return;
            const n = m.length, r0 = clamp(box.r0, 0, n - 1), r1 = clamp(box.r1, 0, n - 1), c0 = clamp(box.c0, 0, n - 1), c1 = clamp(box.c1, 0, n - 1);
            ctx.fillStyle = PG.rgba(C.purple, 0.22); ctx.fillRect(r.x + c0 * r.cs, r.y + r0 * r.cs, (c1 - c0 + 1) * r.cs, (r1 - r0 + 1) * r.cs);
            ctx.strokeStyle = C.purple; ctx.lineWidth = 1.8; ctx.strokeRect(r.x + c0 * r.cs, r.y + r0 * r.cs, (c1 - c0 + 1) * r.cs, (r1 - r0 + 1) * r.cs);
          });
        }
        const r = g.cols[sel.s].maps[sel.ch];
        ctx.strokeStyle = C.gold; ctx.lineWidth = 2.6; ctx.strokeRect(r.x + sel.j * r.cs - 1.5, r.y + sel.i * r.cs - 1.5, r.cs + 3, r.cs + 3);
        ctx.strokeStyle = C.ink; ctx.lineWidth = 1; ctx.strokeRect(r.x + sel.j * r.cs - 3, r.y + sel.i * r.cs - 3, r.cs + 6, r.cs + 6);
      }
    }
    const validPx = s => net && net.stages[s.s] && net.stages[s.s].maps[s.ch] && s.i < net.stages[s.s].maps[s.ch].length && s.j < net.stages[s.s].maps[s.ch].length;
    function attachNet() {
      const el = cvMain.el;
      const hit = pt => {
        if (!net) return null;
        const r0 = el.getBoundingClientRect(), g = netGeo(r0.width, r0.height);
        for (let t = 0; t < g.cols.length; t++) {
          const col = g.cols[t];
          if (pt.y < g.top - 4 && pt.x >= col.x && pt.x < col.x + col.cw) return { kind: 'stage', id: 's' + t, s: t };
          for (let c = 0; c < col.maps.length; c++) {
            const r = col.maps[c], m = net.stages[t].maps[c];
            if (m.length && pt.x >= r.x && pt.x < r.x + r.ts && pt.y >= r.y && pt.y < r.y + r.ts) { const i = Math.min(m.length - 1, Math.floor((pt.y - r.y) / r.cs)), j = Math.min(m.length - 1, Math.floor((pt.x - r.x) / r.cs)); return { kind: 'px', id: `${t},${c},${i},${j}`, s: t, ch: c, i, j, fr: (pt.y - r.y) / r.cs, fc: (pt.x - r.x) / r.cs }; }
          }
        }
        return null;
      };
      const clean = h => (h ? { kind: h.kind, id: h.id, s: h.s, ch: h.ch, i: h.i, j: h.j } : null);
      const off = PG.pointer(el, {
        down: pt => { const h = hit(pt); if (!h || h.kind !== 'px' || h.s !== 0 || st.tool === 'inspect') return false; strokeTo(h.fr, h.fc); return true; },
        drag: pt => { const h = hit(pt); if (h && h.kind === 'px' && h.s === 0) strokeTo(h.fr, h.fc); },
        up: () => endStroke(),
        click: pt => { const h = hit(pt); if (!h) return; if (h.kind === 'px' && h.s === 0 && st.tool !== 'inspect') return; insp.toggle(clean(h)); draw(); },
        hover: pt => { const h = hit(pt); insp.hover(clean(h)); el.style.cursor = h && h.kind === 'px' && h.s === 0 && st.tool !== 'inspect' ? 'crosshair' : h ? 'pointer' : 'default'; drawSoon(); },
        leave: () => { insp.hover(null); drawSoon(); }
      });
      const key = e => {
        const s = insp.pinned, dd = { ArrowLeft: [0, -1], ArrowRight: [0, 1], ArrowUp: [-1, 0], ArrowDown: [1, 0] }[e.key];
        if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); const t = net.stages.length - 1, m = net.stages[t].maps[0]; if (!m.length) return; const i = m.length >> 1; insp.pin({ kind: 'px', id: `${t},0,${i},${i}`, s: t, ch: 0, i, j: i }); draw(); }
        else if (dd && s && s.kind === 'px' && validPx(s)) { e.preventDefault(); const n = net.stages[s.s].maps[s.ch].length, i = clamp(s.i + dd[0], 0, n - 1), j = clamp(s.j + dd[1], 0, n - 1); insp.pin({ kind: 'px', id: `${s.s},${s.ch},${i},${j}`, s: s.s, ch: s.ch, i, j }); draw(); }
      };
      el.addEventListener('keydown', key);
      return () => { off(); el.removeEventListener('keydown', key); };
    }

    /* ---------- Learn view ---------- */
    function learnGeo(w, h) {
      const topH = Math.max(110, Math.min(h * 0.44, 260)), pad = 10;
      const kS = Math.min((w - 4 * pad) * 0.22, topH - 44), lossX = pad * 3 + 2 * kS + 30;
      const rows = 3, cols = 4, bTop = topH + 22, bh = h - bTop - 8, cell = Math.max(10, Math.min((bh - (rows - 1) * 8 - 18) / rows, (w - 2 * pad - 3 * 10 - 30) / cols));
      const gx = (w - (cols * cell + 3 * 10)) / 2;
      return { topH, pad, kS, hid: { x: pad, y: 30, s: kS }, lrn: { x: pad * 2 + kS + 14, y: 30, s: kS }, loss: { x: lossX, y: 30, w: Math.max(60, w - lossX - pad), h: topH - 46 }, cell, rows, cols, gx, gy: bTop + 18 };
    }
    function drawKernelBox(ctx, K, box, o, pl) {
      const C = pl.C, cs = box.s / 3, vmax = Math.max(0.3, ...learn.T.flat().map(Math.abs));
      for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) {
        const x = box.x + b * cs, y = box.y + a * cs;
        if (o.hidden) { ctx.fillStyle = C.sunk; ctx.fillRect(x, y, cs - 2, cs - 2); PG.text(ctx, '?', x + cs / 2, y + cs / 2, { C, bold: true, size: Math.min(22, cs * 0.45), align: 'center', color: C.ink2 }); continue; }
        ctx.fillStyle = css(divC(K[a][b], vmax, pl)); ctx.fillRect(x, y, cs - 2, cs - 2);
        if (o.hist) {   // the path of this weight over the steps
          const H = learn.Ws, n = H.length, from = Math.max(0, n - 400);
          const lo = -vmax, hi = vmax, X = q => x + 3 + (cs - 8) * (q - from) / Math.max(1, n - 1 - from), Y = v => y + cs - 5 - (cs - 10) * (clamp(v, lo, hi) - lo) / (hi - lo);
          if (st.reveal) { ctx.strokeStyle = PG.rgba(C.ink, 0.5); ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(x + 3, Y(learn.T[a][b])); ctx.lineTo(x + cs - 5, Y(learn.T[a][b])); ctx.stroke(); ctx.setLineDash([]); }
          ctx.strokeStyle = PG.rgba(C.purple, 0.8); ctx.lineWidth = 1.3; ctx.beginPath();
          for (let q = from; q < n; q++) { const px = X(q), py = Y(H[q][a][b]); q === from ? ctx.moveTo(px, py) : ctx.lineTo(px, py); }
          ctx.stroke();
        }
        PG.text(ctx, F(K[a][b], cs > 50 ? 3 : 2), x + cs / 2 - 1, y + cs / 2 - 1, { C, bold: true, size: Math.min(15, cs * 0.24), align: 'center', mono: true, halo: true });
        if (o.sel && o.sel.a === a && o.sel.b === b) { ctx.strokeStyle = C.gold; ctx.lineWidth = 3; ctx.strokeRect(x - 1, y - 1, cs, cs); }
      }
    }
    function drawLearn() {
      if (st.mode !== 'learn' || !cvMain || !cvMain.visible() || !learn) return;
      const f = cvMain.fit(), ctx = f.ctx, w = f.w, h = f.h, pl = pal(), C = pl.C, g = learnGeo(w, h), sel = insp && insp.active();
      ctx.fillStyle = C.surface; ctx.fillRect(0, 0, w, h);
      PG.text(ctx, 'Hidden kernel w*', g.hid.x, 16, { C, bold: true, size: 12 });
      drawKernelBox(ctx, learn.T, g.hid, { hidden: !st.reveal }, pl);
      PG.text(ctx, 'Learned kernel w', g.lrn.x, 16, { C, bold: true, size: 12 });
      drawKernelBox(ctx, learn.W, g.lrn, { hist: true, sel: sel && sel.kind === 'lw' ? sel : null }, pl);
      const bTxt = learn.useBias ? `bias b = ${F(learn.b, 3)}` : 'no bias';
      PG.text(ctx, bTxt, g.lrn.x, g.lrn.y + g.lrn.s + 12, { C, size: 11.5, mono: true, color: sel && sel.kind === 'lb' ? C.purple : C.ink2, bold: sel && sel.kind === 'lb' });
      // loss curve (log scale)
      const lb = g.loss, Hs = learn.hist, n = Hs.length;
      PG.text(ctx, 'Loss L (log scale) by step', lb.x, 16, { C, bold: true, size: 12 });
      ctx.fillStyle = C.sunk; ctx.fillRect(lb.x, lb.y, lb.w, lb.h);
      const fin = Hs.filter(v => isFinite(v) && v > 0), lmax = Math.log10(Math.max(...fin, 1e-12)), lmin = Math.min(Math.log10(Math.min(...fin, 1)), lmax - 1);
      const LX = q => lb.x + 4 + (lb.w - 8) * q / Math.max(1, n - 1), LY = v => lb.y + 4 + (lb.h - 8) * (lmax - Math.log10(Math.max(v, 1e-300))) / Math.max(1e-9, lmax - lmin);
      for (let e = Math.ceil(lmin); e <= Math.floor(lmax); e++) { const y = LY(Math.pow(10, e)); ctx.strokeStyle = PG.rgba(C.line, 0.8); ctx.lineWidth = 0.6; ctx.beginPath(); ctx.moveTo(lb.x, y); ctx.lineTo(lb.x + lb.w, y); ctx.stroke(); PG.text(ctx, '1e' + e, lb.x + lb.w - 3, y - 6, { C, size: 9.5, align: 'right', color: C.ink2 }); }
      ctx.strokeStyle = C.teal; ctx.lineWidth = 2; ctx.beginPath();
      Hs.forEach((v, q) => { if (!isFinite(v)) return; const px = LX(q), py = clamp(LY(v), lb.y, lb.y + lb.h); q ? ctx.lineTo(px, py) : ctx.moveTo(px, py); }); ctx.stroke();
      if (sel && sel.kind === 'loss' && sel.t < n) { const px = LX(sel.t), py = clamp(LY(Hs[sel.t]), lb.y, lb.y + lb.h); ctx.beginPath(); ctx.arc(px, py, 5, 0, 7); ctx.fillStyle = C.gold; ctx.fill(); }
      PG.text(ctx, `step ${learn.step}`, lb.x + 4, lb.y + lb.h + 10, { C, size: 10.5, color: C.ink2 });
      if (diverged) PG.text(ctx, 'Diverged: lower the learning rate', lb.x + lb.w / 2, lb.y + lb.h / 2, { C, bold: true, size: 13, align: 'center', color: C.warn, halo: true });
      // training images: input, target, prediction, error
      const heads = ['Input x', 'Target y', 'Prediction ŷ', 'Error ŷ − y'], E = A.lossGrad(learn.X.slice(0, 3), learn.Y.slice(0, 3), learn.W, learn.b).E;
      const vY = Math.max(1e-9, ...learn.Y.slice(0, 3).map(A.absMax));
      heads.forEach((t, q) => PG.text(ctx, t, g.gx + q * (g.cell + 10) + g.cell / 2, g.gy - 9, { C, bold: true, size: 10.5, align: 'center', color: C.ink2 }));
      for (let r = 0; r < g.rows; r++) {
        const y = g.gy + r * (g.cell + 8), maps = [learn.X[r], learn.Y[r], learn.Y[r].map((row, i) => row.map((v, j) => v + E[r][i][j])), E[r]];
        maps.forEach((m, q) => {
          const x = g.gx + q * (g.cell + 10), cs = g.cell / m.length;
          drawMap(ctx, m, x, y, cs, q === 0 ? v => grayC((v + 1) / 2, pl) : q === 3 ? v => divC(v, vY * 0.25, pl) : v => divC(v, vY, pl));
          ctx.strokeStyle = C.line; ctx.lineWidth = 1; ctx.strokeRect(x, y, g.cell, g.cell);
          if (sel && sel.kind === 'lpx' && sel.n === r && q > 0) { ctx.strokeStyle = C.gold; ctx.lineWidth = 2.2; ctx.strokeRect(x + sel.j * cs - 1, y + sel.i * cs - 1, cs + 2, cs + 2); }
          if (sel && sel.kind === 'lpx' && sel.n === r && q === 0) { ctx.strokeStyle = C.purple; ctx.lineWidth = 2; ctx.strokeRect(x + sel.j * cs, y + sel.i * cs, 3 * cs, 3 * cs); }
        });
      }
    }
    function attachLearn() {
      const el = cvMain.el;
      const hit = pt => {
        if (!learn) return null;
        const r0 = el.getBoundingClientRect(), g = learnGeo(r0.width, r0.height), k = g.lrn;
        if (pt.x >= k.x && pt.x < k.x + k.s && pt.y >= k.y && pt.y < k.y + k.s) { const a = Math.floor((pt.y - k.y) / (k.s / 3)), b = Math.floor((pt.x - k.x) / (k.s / 3)); return { kind: 'lw', id: `${a},${b}`, a, b }; }
        if (learn.useBias && pt.x >= k.x && pt.x < k.x + k.s && pt.y >= k.y + k.s && pt.y < k.y + k.s + 22) return { kind: 'lb', id: 'b' };
        const lb = g.loss;
        if (pt.x >= lb.x && pt.x < lb.x + lb.w && pt.y >= lb.y && pt.y < lb.y + lb.h) { const n = learn.hist.length, t = clamp(Math.round((pt.x - lb.x - 4) / Math.max(1, lb.w - 8) * (n - 1)), 0, n - 1); return { kind: 'loss', id: 't' + t, t }; }
        for (let r = 0; r < g.rows; r++) for (let q = 1; q < 4; q++) {
          const x = g.gx + q * (g.cell + 10), y = g.gy + r * (g.cell + 8), m = learn.Y[r], cs = g.cell / m.length;
          if (pt.x >= x && pt.x < x + g.cell && pt.y >= y && pt.y < y + g.cell) { const i = Math.min(m.length - 1, Math.floor((pt.y - y) / cs)), j = Math.min(m.length - 1, Math.floor((pt.x - x) / cs)); return { kind: 'lpx', id: `${r},${i},${j}`, n: r, i, j }; }
        }
        return null;
      };
      return PG.pointer(el, {
        click: pt => { insp.toggle(hit(pt)); drawLearn(); },
        hover: pt => { const h = hit(pt); insp.hover(h); el.style.cursor = h ? 'pointer' : 'default'; drawSoon(); },
        leave: () => { insp.hover(null); drawSoon(); }
      });
    }

    function draw() {
      if (!cvMain || !cvMain.visible()) return;
      if (st.mode === 'conv') drawConv(); else if (st.mode === 'net') drawNet(); else drawLearn();
    }
    let dsoon = 0;
    const drawSoon = () => { cancelAnimationFrame(dsoon); dsoon = requestAnimationFrame(draw); };

    /* ---------- Inspector ---------- */
    const tn = (x, d) => T.n(x, d == null ? 2 : d);
    const sgn = (x, d) => (x < 0 ? '-' : '+') + T.n(Math.abs(x), d == null ? 2 : d);
    // a k×k grid of numbers in the mini canvas, colored by sign
    function miniGrid(ctx, Mx, x, y, cs, vmax, pl, label, fmtd) {
      const C = pl.C, k = Mx.length;
      for (let a = 0; a < k; a++) for (let b = 0; b < k; b++) {
        const v = Mx[a][b], px = x + b * cs, py = y + a * cs;
        ctx.fillStyle = v === null ? C.sunk : css(divC(v, vmax, pl)); ctx.fillRect(px, py, cs - 1, cs - 1);
        if (cs >= 15 && v !== null) PG.text(ctx, F(v, fmtd == null ? 1 : fmtd).replace(/^(−?)0\./, '$1.'), px + cs / 2 - 0.5, py + cs / 2, { C, size: Math.min(10, cs * 0.36), align: 'center', mono: true, color: C.ink });
      }
      ctx.strokeStyle = C.line; ctx.strokeRect(x, y, k * cs - 1, k * cs - 1);
      if (label) PG.text(ctx, label, x + k * cs / 2, y + k * cs + 9, { C, size: 10, align: 'center', color: C.ink2 });
    }
    function convCard(i, j, fromScan) {
      const pl = pal(), C = pl.C, o = kOpts(), k = st.K.length, mh = out.length, mw = mh ? out[0].length : 0;
      if (!(i < mh && j < mw)) return null;
      const e = img.color ? A.convAtMulti(img.ch, chanK(), o, i, j) : A.convAt(img.ch[0], st.K, o, i, j);
      const y = st.relu ? Math.max(0, e.total) : e.total;
      const r0 = i * st.s - o.pad, c0 = j * st.s - o.pad;
      const nz = e.terms.filter(t => t.prod !== 0).length, npad = e.terms.filter(t => t.pad).length;
      const rows = [['weight × input', '= product']];
      if (img.color) e.perChannel.forEach((v, c) => rows.push([`<span class="cn-tag" style="--c:${C.P[[5, 6, 0][c]]}">${CH[c]}</span> subtotal`, F(v, 3)]));
      e.terms.forEach(t => rows.push([`${img.color ? CH[t.ch][0].toUpperCase() + ' ' : ''}w<sub>${t.a + 1},${t.b + 1}</sub> · ${t.pad ? 'padding' : `x(${t.r},${t.c})`}`, `${F(t.w, 2)} × ${F(t.x, 2)} = ${F(t.prod, 3)}`]));
      rows.push(['bias b', F(e.bias, 3)], ['<b>total</b>', `<b>${F(e.total, 3)}</b>`]);
      if (st.relu) rows.push(['ReLU: max(0, total)', `<b>${F(y, 3)}</b>`]);
      const body = `<p>The window's top-left tap sits at input row ${i}·${st.s} − ${o.pad} = ${r0}, column ${j}·${st.s} − ${o.pad} = ${c0}${st.d > 1 ? `, and its taps are ${st.d} pixels apart (dilation)` : ''}. Multiply each kernel weight by the pixel under it, add the ${k * k * img.ch.length} products and the bias.${npad ? ` ${npad} taps fall on padding, which is zero.` : ''}${nz === 0 ? ' Every product is zero here: the window sees a flat black patch, so only the bias is left.' : ''}</p>`;
      const card = {
        kicker: fromScan ? `Sliding window · pixel ${scan.filled} of ${scan.total}` : `Output pixel (${i}, ${j})`, color: C.purple,
        title: `y(${i}, ${j}) = ${F(y, 3)}`, body, rows,
        mini: (ctx, w, h) => {
          if (img.color) {
            const per = [0, 1, 2].map(c => { const g = A.grid(k, k); e.terms.filter(t => t.ch === c).forEach(t => (g[t.a][t.b] = t.prod)); return g; });
            const vm = Math.max(1e-9, ...e.terms.map(t => Math.abs(t.prod))), cs = Math.min((w - 40) / (3 * k), (h - 30) / k);
            per.forEach((g, c) => miniGrid(ctx, g, 10 + c * (k * cs + 12), 6, cs, vm, pl, `${CH[c]} products, Σ = ${F(e.perChannel[c], 2)}`, 2));
            return;
          }
          const patch = A.grid(k, k), prod = A.grid(k, k);
          e.terms.forEach(t => { patch[t.a][t.b] = t.x; prod[t.a][t.b] = t.prod; });
          const cs = Math.min((w - 70) / (3 * k), (h - 26) / k), gw = k * cs, x1 = 6, x2 = x1 + gw + 22, x3 = x2 + gw + 22;
          miniGrid(ctx, patch, x1, 4, cs, 1, pl, 'input patch', 2);
          PG.text(ctx, '⊙', x1 + gw + 11, 4 + gw / 2, { C, size: 15, align: 'center', bold: true, color: C.ink2 });
          miniGrid(ctx, st.K, x2, 4, cs, Math.max(1e-9, ...st.K.flat().map(Math.abs)), pl, 'kernel', 2);
          PG.text(ctx, '=', x2 + gw + 11, 4 + gw / 2, { C, size: 15, align: 'center', bold: true, color: C.ink2 });
          miniGrid(ctx, prod, x3, 4, cs, Math.max(1e-9, ...e.terms.map(t => Math.abs(t.prod))), pl, `products, Σ = ${F(e.dot, 2)}`, 2);
        }
      };
      if (!fromScan) {
        card.tex = [`y_{${i},${j}}=b+\\sum_{a,b}w_{a,b}\\,x_{${i}\\cdot${st.s}+a\\cdot${st.d}-${o.pad},\\;${j}\\cdot${st.s}+b\\cdot${st.d}-${o.pad}}`,
          `=${tn(e.bias)}${sgn(e.dot, 3)}=${tn(e.total, 3)}` + (st.relu ? `,\\quad \\max(0,\\,${tn(e.total, 3)})=${tn(y, 3)}` : '')];
        card.foot = 'Hover the kernel numbers under the picture to see which tap each weight is. The gold rings mark the selected tap or pixel.';
      } else card.foot = 'The Inspector follows the window while it slides. Pause and click any output pixel to pin it.';
      return card;
    }
    function inCard(r, c) {
      const pl = pal(), C = pl.C, p = curPad();
      if (r < -p || c < -p || r >= N + p || c >= N + p) return null;
      const pad = r < 0 || c < 0 || r >= N || c >= N, us = usersOf(r, c);
      const vals = pad ? '0 (padding)' : img.color ? img.ch.map((ch, q) => `${CH[q]} ${F(ch[r][c], 2)}`).join(', ') : F(img.ch[0][r][c], 3);
      return {
        kicker: pad ? 'Padding pixel' : `Input pixel (${r}, ${c})`, color: C.gold, title: `x(${r}, ${c}) = ${vals}`,
        body: (pad ? `<p>Padding adds ${p} ring${p > 1 ? 's' : ''} of zeros around the image. The window can then center on edge pixels, and the output keeps more of its size.</p>` : '<p>This pixel is used by every output whose window covers it, each time with a different kernel weight (gold on the output).</p>')
          + `<p>${us.length ? `It feeds ${us.length} output pixel${us.length > 1 ? 's' : ''}.` : 'No window lands on it: with this stride and size, the pixel is skipped.'}${st.s > 1 && us.length < st.K.length ** 2 && !pad ? ' A stride above 1 skips window positions, so a pixel meets fewer weights.' : ''}</p>`,
        rows: [['output pixel', 'weight that meets it']].concat(us.slice(0, 25).map(u => [`y(${u.i}, ${u.j})`, `w<sub>${u.a + 1},${u.b + 1}</sub> = ${F(u.w, 3)}`]))
      };
    }
    function kwCard(a, b) {
      const pl = pal(), C = pl.C, k = st.K.length;
      if (a >= k || b >= k) return null;
      const fo = focusOut(), o = kOpts(), card = {
        kicker: `Kernel weight, row ${a + 1}, column ${b + 1}`, color: C.gold, title: `w<sub>${a + 1},${b + 1}</sub> = ${F(st.K[a][b], 3)}`,
        body: `<p>This weight always multiplies the pixel ${a * st.d} rows below and ${b * st.d} columns right of the window's top-left tap${st.d > 1 ? ` (offsets times the dilation ${st.d})` : ''}. The same weight is reused at every window position: that weight sharing is why a convolution layer has only k² weights per channel, however big the image.</p>`
      };
      if (fo) {
        const e = img.color ? A.convAtMulti(img.ch, chanK(), o, fo[0], fo[1]) : A.convAt(img.ch[0], st.K, o, fo[0], fo[1]);
        card.rows = [['at output', `y(${fo[0]}, ${fo[1]})`]].concat(e.terms.filter(t => t.a === a && t.b === b).map(t => [`${img.color ? CH[t.ch] + ': ' : ''}${t.pad ? 'padding' : `x(${t.r},${t.c})`}`, `${F(t.w, 2)} × ${F(t.x, 2)} = ${F(t.prod, 3)}`]));
      } else card.foot = 'Select an output pixel to see what this weight multiplies there.';
      return card;
    }
    function netCard(sel) {
      if (!validPx(sel)) return null;
      const pl = pal(), C = pl.C, e = A.pipelineAt(net, sel.s, sel.ch, sel.i, sel.j), stg = net.stages[sel.s], name = stg.names ? stg.names[sel.ch] : 'grayscale input';
      const rfTex = e.rf.length ? 'r=1' + e.rf.map(t => `+${t.d > 1 ? t.d + '\\cdot' : ''}(${t.k}-1)\\cdot${t.jump}`).join('') + `=${e.rfSize}` : 'r=1';
      const n0 = N, b = e.box, inside = b.r0 >= 0 && b.c0 >= 0 && b.r1 < n0 && b.c1 < n0;
      const card = { kicker: `${stg.name} · map ${sel.ch + 1}${stg.names ? ': ' + esc(name) : ''}`, color: sel.s ? C.P[sel.ch % 8] : C.ink2, title: `Pixel (${sel.i}, ${sel.j}) = ${F(e.value, 3)}` };
      const rfRow = [['receptive field', `${e.rfSize}×${e.rfSize} input pixels`], ['input rows', `${b.r0} to ${b.r1}`], ['input columns', `${b.c0} to ${b.c1}`]];
      const rfNote = `<p>Its receptive field (purple boxes) is the part of the input it can see: ${e.rfSize}×${e.rfSize} pixels${inside ? '' : ', partly in the padding'}. Each layer widens it by (k − 1) times the product of the strides below.</p>`;
      if (e.kind === 'input') { card.body = '<p>A pixel of the grayscale input (a color picture is turned to gray first). Paint on the input with the brush and watch every map react.</p>'; card.rows = rfRow; }
      else if (e.kind === 'conv') {
        card.body = `<p>A first-layer pixel: nine products of the kernel "${esc(name)}" with the 3×3 input patch, no bias. Negative values (orange) mean the opposite pattern.</p>` + rfNote;
        card.tex = [`z=\\sum_{a,b}w_{a,b}\\,x_{${sel.i}+a-${net.cfg.p},\\,${sel.j}+b-${net.cfg.p}}=${tn(e.e.total, 3)}`, rfTex];
        card.rows = [['weight × input', '= product']].concat(e.e.terms.map(t => [`w<sub>${t.a + 1},${t.b + 1}</sub> · ${t.pad ? 'pad' : `x(${t.r},${t.c})`}`, `${fk(t.w)} × ${F(t.x, 2)} = ${F(t.prod, 3)}`])).concat([['<b>total</b>', `<b>${F(e.e.total, 3)}</b>`]]).concat(rfRow);
      } else if (e.kind === 'relu') {
        card.body = '<p>The rectified linear unit (ReLU) keeps positive values and sets negative ones to zero. Each edge kernel therefore keeps only one direction of edge, which is why the bank has both signs.</p>' + rfNote;
        card.tex = [`\\text{ReLU}(z)=\\max(0,\\,${tn(e.z, 3)})=${tn(e.value, 3)}`, rfTex]; card.rows = rfRow;
      } else if (e.kind === 'pool') {
        const typ = net.cfg.pool.type, win = e.e.win >= 0 ? e.e.cells[e.e.win] : null;
        card.body = (typ === 'max' ? `<p>Max pooling keeps the largest value in its ${net.cfg.ps}×${net.cfg.ps} window: the strongest response nearby. Only the winner passes on; shifting the pattern by a pixel inside the window changes nothing.</p>` : `<p>Average pooling takes the mean of its ${net.cfg.ps}×${net.cfg.ps} window: a smoothed, smaller map.</p>`) + rfNote;
        card.tex = [typ === 'max' ? `\\max(${e.e.cells.map(c => tn(c.v, 2)).join(',')})=${tn(e.value, 3)}` : `\\tfrac{1}{${e.e.cells.length}}(${tn(e.e.sum, 3)})=${tn(e.value, 3)}`, rfTex];
        card.rows = [['window pixel', 'value']].concat(e.e.cells.map((c, q) => [`(${c.r}, ${c.c})${q === e.e.win ? ' <b>winner</b>' : ''}`, F(c.v, 3)])).concat(win ? [] : [['average', F(e.value, 3)]]).concat(rfRow);
      } else {
        const per = e.e.perChannel, top = per.map((v, c) => [v, c]).sort((p2, q) => Math.abs(q[0]) - Math.abs(p2[0]))[0][1];
        card.body = `<p>A second-layer pixel sums a 3×3 kernel over each of the ${per.length} pooled maps (${per.length * 9} products), adds the bias, then applies ReLU. Its kernels are hand-set to mean "${esc(name)}".</p>` + rfNote;
        card.tex = [`z=b+\\sum_{c}\\sum_{a,b}w^{(c)}_{a,b}\\,h^{(c)}_{\\cdot}=${tn(e.e.bias)}${sgn(e.e.dot, 3)}=${tn(e.e.total, 3)}`, `\\text{ReLU}(z)=${tn(e.value, 3)}`, rfTex];
        card.rows = [['input map', 'Σ of its 9 products']].concat(per.map((v, c) => [`<span class="cn-tag" style="--c:${C.P[c % 8]}">${c + 1}</span> ${esc(net.b1[c].name)}`, F(v, 3)]))
          .concat([['bias', F(e.e.bias, 2)], ['<b>total z</b>', `<b>${F(e.e.total, 3)}</b>`]])
          .concat([[`<i>products from map ${top + 1}</i>`, '']]).concat(e.e.terms.filter(t => t.ch === top).map(t => [`w<sub>${t.a + 1},${t.b + 1}</sub> · ${t.pad ? 'pad' : `h(${t.r},${t.c})`}`, `${F(t.w, 2)} × ${F(t.x, 2)} = ${F(t.prod, 3)}`])).concat(rfRow);
      }
      card.mini = (ctx, w, h) => {
        const x0 = net.stages[0].maps[0], s0 = Math.min(h - 6, (w - 16) / 2), cs = s0 / N;
        drawMap(ctx, x0, 4, 3, cs, v => grayC(v, pl));
        ctx.strokeStyle = C.line; ctx.strokeRect(4, 3, s0, s0);
        const r0 = clamp(b.r0, 0, N - 1), r1 = clamp(b.r1, 0, N - 1), c0 = clamp(b.c0, 0, N - 1), c1 = clamp(b.c1, 0, N - 1);
        ctx.fillStyle = PG.rgba(C.purple, 0.25); ctx.fillRect(4 + c0 * cs, 3 + r0 * cs, (c1 - c0 + 1) * cs, (r1 - r0 + 1) * cs);
        ctx.strokeStyle = C.purple; ctx.lineWidth = 2; ctx.strokeRect(4 + c0 * cs, 3 + r0 * cs, (c1 - c0 + 1) * cs, (r1 - r0 + 1) * cs);
        const m = stg.maps[sel.ch], x2 = 12 + s0, c2 = s0 / m.length, vmax = stageScale(stg);
        drawMap(ctx, m, x2, 3, c2, stg.kind === 'input' ? v => grayC(v, pl) : stg.kind === 'conv' ? v => divC(v, vmax, pl) : v => posC(v, vmax, pl.P[sel.ch % 8], pl));
        ctx.strokeStyle = C.line; ctx.lineWidth = 1; ctx.strokeRect(x2, 3, s0, s0);
        ctx.strokeStyle = C.gold; ctx.lineWidth = 2.2; ctx.strokeRect(x2 + sel.j * c2 - 1, 3 + sel.i * c2 - 1, c2 + 2, c2 + 2);
      };
      card.foot = 'Left: the input with the receptive field. Right: this map, zoomed. Arrow keys move the pinned pixel.';
      return card;
    }
    function stageCard(t) {
      const C = PG.col(), s = net.stages[t], prev = t ? net.stages[t - 1] : null, n = prev ? prev.maps[0].length : N, m = s.maps[0].length, L2 = s.layer;
      const shapeTex = L2 && s.kind !== 'relu' ? `\\left\\lfloor\\frac{${n}+2\\cdot${L2.p}-(${L2.k}-1)-1}{${L2.s}}\\right\\rfloor+1=${m}` : null;
      const what = ({
        input: () => 'The picture, as one channel of 28×28 numbers between 0 and 1.',
        conv: () => `${s.maps.length} kernels of 3×3 slide over the input; each gives one feature map. Weights: ${s.maps.length}×9 = ${s.maps.length * 9}.`,
        relu: () => 'The rectified linear unit (ReLU) clips every negative value to zero, channel by channel. The size does not change.',
        pool: () => `${net.cfg.pool.type === 'max' ? 'Max' : 'Average'} pooling shrinks each map by its window of ${net.cfg.ps}×${net.cfg.ps} with stride ${net.cfg.ps}. No weights.`,
        conv2: () => `${s.maps.length} kernels, each 3×3×${prev.maps.length} (one 3×3 slice per input map), plus a bias, then ReLU. Weights: ${s.maps.length}×(${prev.maps.length}×9 + 1) = ${s.maps.length * (prev.maps.length * 9 + 1)}.`
      })[s.kind]();
      return { kicker: 'Stage', color: C.blue, title: `${s.name}: ${s.maps.length}×${m}×${m}`, body: `<p>${what}</p>`, tex: shapeTex, rows: (s.names || ['grayscale input']).map((nm, c) => [`map ${c + 1}`, esc(nm)]) };
    }
    function learnWCard(a, b) {
      const pl = pal(), C = pl.C, g = A.lossGrad(learn.X, learn.Y, learn.W, learn.b), gt = A.gradTerms(learn.X, g.E, a, b, g.M), h = 1e-5;
      const Wp = learn.W.map(r => r.slice()), Wm = learn.W.map(r => r.slice()); Wp[a][b] += h; Wm[a][b] -= h;
      const fd = (A.lossGrad(learn.X, learn.Y, Wp, learn.b).L - A.lossGrad(learn.X, learn.Y, Wm, learn.b).L) / (2 * h);
      const w = learn.W[a][b], gg = g.gW[a][b], v = learn.beta * learn.vW[a][b] - learn.lr * gg;
      const rows = [['image, position: e × x', '= term']].concat(gt.terms.slice(0, 8).map(t => [`#${t.n + 1}, (${t.i}, ${t.j}): ${F(t.e, 3)} × ${F(t.x, 2)}`, F(t.prod, 4)]))
        .concat([['…', `${gt.terms.length - 8} more terms`], ['sum of all terms', F(gt.sum, 4)], [`÷ M = ${g.M}`, `<b>${F(gt.g, 5)}</b>`], ['central difference check', F(fd, 5)]]);
      if (st.reveal) rows.push(['hidden value w*', F(learn.T[a][b], 3)]);
      return {
        kicker: `Learned weight, row ${a + 1}, column ${b + 1}`, color: C.purple, title: `w<sub>${a + 1},${b + 1}</sub> = ${F(w, 4)}, gradient ${F(gg, 5)}`,
        body: `<p>The gradient adds, over every output position of all ${learn.X.length} training images, the error e = ŷ − y times the input pixel this weight multiplied there. If errors are positive where that pixel is bright, lowering the weight lowers the loss.</p>`,
        tex: [`\\frac{\\partial L}{\\partial w_{${a + 1}${b + 1}}}=\\frac{1}{M}\\sum_{n,i,j}e_{n,i,j}\\,x_n[i+${a}][j+${b}]=\\frac{${tn(gt.sum, 4)}}{${g.M}}=${tn(gg, 5)}`,
          learn.beta > 0 ? `v\\leftarrow ${tn(learn.beta)}\\,v-${tn(learn.lr, 3)}\\cdot(${tn(gg, 5)}),\\quad w\\leftarrow ${tn(w, 4)}${sgn(v, 4)}=${tn(w + v, 4)}` : `w\\leftarrow w-\\eta\\,\\frac{\\partial L}{\\partial w}=${tn(w, 4)}-${tn(learn.lr, 3)}\\cdot(${tn(gg, 5)})=${tn(w + v, 4)}`],
        rows,
        mini: (ctx, W, H) => {
          const Ws = learn.Ws, n = Ws.length, vals = Ws.map(q => q[a][b]).concat(st.reveal ? [learn.T[a][b]] : []), lo = Math.min(...vals) - 0.05, hi = Math.max(...vals) + 0.05;
          const X = q => 8 + (W - 16) * q / Math.max(1, n - 1), Y = v2 => H - 16 - (H - 30) * (v2 - lo) / (hi - lo || 1);
          if (st.reveal) { ctx.setLineDash([4, 3]); ctx.strokeStyle = C.ink2; ctx.beginPath(); ctx.moveTo(8, Y(learn.T[a][b])); ctx.lineTo(W - 8, Y(learn.T[a][b])); ctx.stroke(); ctx.setLineDash([]); }
          ctx.strokeStyle = C.purple; ctx.lineWidth = 2; ctx.beginPath(); Ws.forEach((q, t) => (t ? ctx.lineTo(X(t), Y(q[a][b])) : ctx.moveTo(X(t), Y(q[a][b])))); ctx.stroke();
          PG.text(ctx, `this weight over ${n - 1} steps${st.reveal ? ' · dashed: the hidden value' : ''}`, 8, 9, { C, size: 10.5, color: C.ink2 });
        },
        foot: 'The central difference (L(w + h) − L(w − h)) / 2h, with h = 0.00001, checks the formula numerically: the two numbers should agree.'
      };
    }

    insp = PG.inspector(L.insp, {
      same: (a, b) => a && b && a.kind === b.kind && a.id === b.id,
      idle: () => {
        const C = PG.col();
        if (st.mode === 'conv') {
          if (scan.on && scan.filled > 0 && out.length) { const mw = out[0].length, q = scan.filled - 1, c = convCard(Math.floor(q / mw), q % mw, true); if (c) return c; }
          const k = st.K.length, p = curPad(), m = A.outSize(N, k, st.s, p, st.d);
          return {
            kicker: 'Convolve', color: C.blue, title: 'What a convolution computes',
            body: '<p>A small grid of weights, the kernel, slides over the image. At each position it multiplies the weights by the pixels under them and adds the products (and a bias). The sums form a new image, the feature map. Deep learning libraries do this without flipping the kernel, which mathematicians call cross-correlation; everyone still says convolution.</p>'
              + `<p><b>Why the size changes.</b> The window must fit inside the (padded) image. Padding p adds room at the edges, dilation d spreads the taps so the window spans d(k − 1) + 1 pixels, and stride s skips positions. With your settings: n = ${N}, k = ${k}, p = ${p}, d = ${st.d}, s = ${st.s}, so the output is ${m}×${m}.</p>`,
            tex: ['y_{i,j}=b+\\sum_{a=0}^{k-1}\\sum_{b=0}^{k-1}w_{a,b}\\;x_{\\,is+ad-p,\\;js+bd-p}', `m=\\left\\lfloor\\frac{n+2p-d(k-1)-1}{s}\\right\\rfloor+1=\\left\\lfloor\\frac{${N}+${2 * p}-${st.d * (k - 1)}-1}{${st.s}}\\right\\rfloor+1=${m}`],
            foot: 'Paint on the input with the brush. Hover or click any output pixel for its sum; switch the pointer to Inspect to explain input pixels. Play slides the window.'
          };
        }
        if (st.mode === 'net') {
          const Ls = net ? A.layersTo(net, net.stages.length - 1) : [], steps = A.rfSteps(Ls.filter(l => l.k > 1));
          return {
            kicker: 'CNN pipeline', color: C.blue, title: 'Pooling and receptive fields',
            body: '<p>A convolutional neural network (CNN) stacks convolution layers, each followed by a rectified linear unit (ReLU), with pooling in between. The first layer finds edges and spots; the second combines those maps into larger patterns. These weights are set by hand so each map has a meaning; a trained network finds its own.</p>'
              + '<p><b>Pooling</b> summarizes each small window by its maximum or its average. The maps get smaller, later layers see more of the picture for the same 3×3 kernel, and small shifts of the input matter less.</p>'
              + '<p><b>Receptive field.</b> A pixel deep in the network depends on a square of input pixels. Each layer adds (k − 1) times the product of all strides below it, so pooling makes the field grow fast. Click any pixel to light up its field on every earlier map.</p>',
            tex: ['r_l=r_{l-1}+(k_l-1)\\prod_{i<l}s_i,\\qquad r_0=1', steps.length ? 'r=1' + steps.map(t => `+(${t.k}-1)\\cdot${t.jump}`).join('') + `=${steps[steps.length - 1].r}` : 'r=1'],
            rows: net ? net.stages.slice(1).map((s, t) => [s.name, `${A.rfSize(A.layersTo(net, t + 1))}×${A.rfSize(A.layersTo(net, t + 1))}`]) : [],
            foot: 'With dilation d, a layer adds d(k − 1) instead of (k − 1). Hover a column title for that stage\'s shape arithmetic.'
          };
        }
        return {
          kicker: 'Learn a kernel', color: C.blue, title: 'Gradient descent finds the hidden kernel',
          body: '<p>A 3×3 kernel w* is hidden. You see only what it does: six training images x and their outputs y = x ⋆ w* (⋆ is the valid convolution, as in the other views). The learner starts from small random weights and repeats: predict ŷ = x ⋆ w + b, measure the squared error, and step every weight against its gradient.</p><p>The loss is a quadratic bowl in the nine weights, so gradient descent reaches the bottom, and with varied enough images the bottom is exactly w*. Smooth images (digits and letters) leave some directions flat, so learning is slower.</p>',
          tex: ['L=\\frac{1}{2M}\\sum_{n,i,j}\\big(\\hat y_{n,i,j}-y_{n,i,j}\\big)^2', '\\frac{\\partial L}{\\partial w_{a,b}}=\\frac{1}{M}\\sum_{n,i,j}e_{n,i,j}\\,x_n[i+a][j+b],\\qquad w\\leftarrow w-\\eta\\,\\nabla_w L'],
          foot: 'Click a learned weight for its gradient with the numbers, the loss curve for one step, or a pixel of the prediction or error maps.'
        };
      },
      explain: sel => {
        const C = PG.col();
        if (sel.kind === 'out') return convCard(sel.i, sel.j, false) || { title: 'Outside the output', body: '<p>The settings changed and this pixel no longer exists.</p>' };
        if (sel.kind === 'in') return inCard(sel.r, sel.c);
        if (sel.kind === 'kw') return kwCard(sel.a, sel.b);
        if (sel.kind === 'px') return netCard(sel) || { title: 'Not in this network', body: '<p>The settings changed and this pixel no longer exists.</p>' };
        if (sel.kind === 'stage') return net ? stageCard(sel.s) : null;
        if (!learn) return null;
        if (sel.kind === 'lw') return learnWCard(sel.a, sel.b);
        if (sel.kind === 'lb') {
          const g = A.lossGrad(learn.X, learn.Y, learn.W, learn.b);
          return { kicker: 'Learned bias', color: C.purple, title: `b = ${F(learn.b, 4)}, gradient ${F(g.gb, 5)}`, body: '<p>The bias is added to every output, so its gradient is simply the average error. The hidden kernel has no bias, so b should go to zero.</p>', tex: [`\\frac{\\partial L}{\\partial b}=\\frac{1}{M}\\sum_{n,i,j}e_{n,i,j}=${tn(g.gb, 5)}`, `b\\leftarrow ${tn(learn.b, 4)}-${tn(learn.lr, 3)}\\cdot(${tn(g.gb, 5)})`] };
        }
        if (sel.kind === 'loss') {
          const t = Math.min(sel.t, learn.hist.length - 1), L0 = learn.hist[0], Lt = learn.hist[t];
          return { kicker: 'Loss curve', color: C.teal, title: `Step ${t}: L = ${F(Lt, 5)}`, body: `<p>The mean squared error over all ${learn.X.length} images, halved. The vertical axis is logarithmic: a straight downward line means the error shrinks by the same factor every step, as gradient descent does on a quadratic bowl.</p>`, tex: 'L=\\frac{1}{2M}\\sum_{n,i,j}e_{n,i,j}^2', rows: [['start (step 0)', F(L0, 5)], [`step ${t}`, F(Lt, 5)], ['ratio', isFinite(Lt / L0) ? F(Lt / L0, 4) : '–'], ['learning rate η', F(learn.lr, 3)], ['momentum β', F(learn.beta, 2)]] };
        }
        if (sel.kind === 'lpx') {
          const x = learn.X[sel.n], E = A.lossGrad([x], [learn.Y[sel.n]], learn.W, learn.b).E[0], e = A.convAt(x, learn.W, { bias: learn.b }, sel.i, sel.j), y = learn.Y[sel.n][sel.i][sel.j];
          return {
            kicker: `Training image ${sel.n + 1}, output (${sel.i}, ${sel.j})`, color: C.gold, title: `ŷ = ${F(e.total, 4)}, y = ${F(y, 4)}, e = ${F(E[sel.i][sel.j], 4)}`,
            body: `<p>The prediction uses the current weights on the 3×3 patch (purple on the input). The target came from the hidden kernel${st.reveal ? '' : ' (tick "Reveal" to see it)'}. This error e is multiplied by each patch pixel and added into the gradient of the weight that touched it.</p>`,
            tex: [`\\hat y=b+\\sum_{a,b}w_{a,b}\\,x[${sel.i}+a][${sel.j}+b]=${tn(e.bias, 3)}${sgn(e.dot, 4)}=${tn(e.total, 4)}`, `e=\\hat y-y=${tn(e.total, 4)}-(${tn(y, 4)})=${tn(E[sel.i][sel.j], 4)}`],
            rows: [['w × x', '= product']].concat(e.terms.map(t => [`w<sub>${t.a + 1},${t.b + 1}</sub> · x(${t.r},${t.c})`, `${F(t.w, 3)} × ${F(t.x, 2)} = ${F(t.prod, 4)}`]))
          };
        }
        return null;
      },
      onPin: () => draw()
    });

    /* ---------- start ---------- */
    buildStage(); syncRail();
    if (st.mode === 'learn') newLearn();
    changed();
    const offR = PG.onResize(L.stage, () => draw()), offT = PG.onTheme(() => { paintKernel(); draw(); insp.refresh(); });
    api.about(`<h2>How to use this lab</h2>
<ul><li><b>Convolve.</b> Paint on the 28×28 input with the brush (or pick a picture), choose a kernel, and set the stride, padding and dilation. The output updates as you paint. Hover or click any output pixel: the purple window shows the pixels it reads, and the Inspector lists every product in its sum. Drag the kernel numbers under the picture up or down to change them, or click one and type. Play slides the window across the image.</li>
<li><b>CNN pipeline.</b> The same picture goes through a small convolutional neural network (CNN): six detectors (four edge directions, a spot detector and a blur), a rectified linear unit (ReLU), pooling, a second convolution layer and pooling again. The shape of every stage is printed under it. Click a pixel in any map: its receptive field lights up on every earlier map, and the Inspector shows the sum, the ReLU or the pooling window behind it.</li>
<li><b>Learn a kernel.</b> A kernel is hidden; the lab sees only images and their filtered versions, and trains a 3×3 kernel by gradient descent until it reproduces them. Click a learned weight for its gradient, computed term by term and checked against a finite difference.</li></ul>
<h2>Things to try</h2>
<ul><li>Digit 3 with Sobel x, then Sobel y. Where is the output positive, where negative, and why does each kernel miss the edges the other finds?</li>
<li>Laplacian on the gradient picture: why is the output zero almost everywhere, even though the picture changes from left to right?</li>
<li>Set a 5×5 box blur, stride 2, dilation 2 and "same" padding. Predict the output size with the formula before looking at the canvas.</li>
<li>Color scene with the outline kernel: set the gain on red to 1 and green and blue to 0, then try −1 on blue. Which shapes remain?</li>
<li>In the pipeline, click a pixel of the last map with 2×2 pooling, then switch to 3×3 pooling. How much bigger does the receptive field get, and why does pooling grow it faster than another conv layer?</li>
<li>Learn Sobel x on random noise, then on digits and letters with the same learning rate. Why are the smooth images slower? Raise η to 0.6 on the digits and watch the loss.</li>
<li>Paint a single dot on a blank image and apply each kernel: the output is the kernel itself, mirrored. That mirror is the one difference between cross-correlation and convolution.</li></ul>
<p>The convolutions, pooling, receptive fields and gradients are written from scratch for this page and checked against SciPy and NumPy (stride, padding, dilation, multi-channel sums, pooling windows, receptive fields by perturbation, and the gradient by finite differences).</p>`);
    return {
      destroy() {
        runScan.stop(); runLearn.stop(); offR(); offT(); insp.destroy(); if (offPtr) offPtr();
        cancelAnimationFrame(dsoon); cancelAnimationFrame(paintRaf); clearTimeout(rT); clearTimeout(saveT);
      }
    };
  });
})();
