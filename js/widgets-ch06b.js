/* Chapter 6 figures, part 2 (instructor, Dec 2026).
     Widgets.c6bio  Explainer: a real neuron and an artificial one, matched part by part (6.1)
     Widgets.c6zoo  Explainer: a zoo of network types by family, each linked to the section that teaches it (6.2);
                    drawn for this course, inspired by F. van Veen's Neural Network Zoo (Asimov Institute, 2016)
   Contract: Widgets.NAME(el, ctx) -> { redraw(), onSlide(), destroy() }. SVG drawn with the palette tokens. */
(function () {
  'use strict';
  const root = typeof window !== 'undefined' ? window : globalThis;
  const W = (root.Widgets = root.Widgets || {});

  /* ---- the zoo: [name, abbreviation, family, diagram, section that teaches it (or null), one line, newer than the 2016 chart] */
  const L = (t, n) => Array(n).fill(t);
  const ZOO = [
    ['Perceptron', 'P', 'Feedforward', { layers: [L('i', 2), L('o', 1)] }, '6.1', 'One neuron: a weighted sum and a step. It can only draw a straight line.'],
    ['Feedforward network', 'FF', 'Feedforward', { layers: [L('i', 3), L('h', 4), L('o', 2)] }, '6.2', 'Layers of neurons, each connected to the next. The workhorse, trained by backpropagation.'],
    ['Deep feedforward network', 'DFF', 'Feedforward', { layers: [L('i', 3), L('h', 4), L('h', 4), L('h', 4), L('o', 2)] }, '6.2', 'The same with many hidden layers. Chapter 7 is about training it.'],
    ['Radial basis function network', 'RBF', 'Feedforward', { layers: [L('i', 3), L('p', 4), L('o', 1)] }, null, 'Each hidden unit responds to the distance from a center. The idea returns as the RBF kernel of support vector machines (4.10).'],
    ['Deep residual network', 'ResNet', 'Feedforward', { layers: [L('i', 3), L('h', 3), L('h', 3), L('h', 3), L('h', 3), L('o', 2)], skip: true }, '9.1', 'Skip connections add a layer\'s input to its output, so the network can be very deep.'],
    ['Extreme learning machine', 'ELM', 'Feedforward', { layers: [L('i', 3), L('h', 4), L('h', 4), L('o', 2)], conn: 'rand' }, null, 'Random, fixed hidden weights; only the output layer is trained.'],
    ['Convolutional network', 'CNN', 'Convolutional', { layers: [L('i', 5), L('k', 4), L('c', 3), L('h', 3), L('o', 2)], conn: 'local' }, '9.1', 'Small kernels slide over an image and find local patterns, layer by layer.'],
    ['Transposed-convolution decoder', 'DN', 'Convolutional', { layers: [L('i', 2), L('h', 3), L('c', 3), L('k', 4), L('o', 5)] }, '9.6', 'Convolution run backwards: it upsamples, as in the decoder half of a segmentation network (U-Net).'],
    ['Deep convolutional inverse graphics network', 'DCIGN', 'Convolutional', { layers: [L('i', 4), L('k', 3), L('p', 2), L('k', 3), L('m', 4)], conn: 'local', localN: 1 }, null, 'A convolutional variational autoencoder that learns pose and lighting as separate factors.'],
    ['Capsule network', 'CapsNet', 'Convolutional', 'caps', null, 'Groups of neurons (capsules) describe a part and its pose instead of one number.'],
    ['Recurrent network', 'RNN', 'Recurrent', { layers: [L('i', 3), L('r', 3), L('r', 3), L('o', 2)] }, '9.2', 'Its hidden state loops back, so it reads a sequence one step at a time.'],
    ['Long short-term memory', 'LSTM', 'Recurrent', { layers: [L('i', 3), L('l', 3), L('l', 3), L('o', 2)] }, '9.2', 'Memory cells with input, forget and output gates keep information over long sequences.'],
    ['Gated recurrent unit', 'GRU', 'Recurrent', { layers: [L('i', 3), L('g', 3), L('g', 3), L('o', 2)] }, '9.2', 'A lighter LSTM with two gates.'],
    ['Echo state network', 'ESN', 'Recurrent', { layers: [L('i', 3), L('r', 4), L('r', 4), L('o', 2)], conn: 'rand' }, null, 'A random, fixed recurrent reservoir; only the readout is trained.'],
    ['Liquid state machine', 'LSM', 'Recurrent', { layers: [L('i', 3), L('s', 4), L('s', 4), L('o', 2)], conn: 'rand' }, null, 'Like an echo state network, with spiking neurons.'],
    ['Neural Turing machine', 'NTM', 'Recurrent', 'ntm', null, 'A recurrent controller that reads from and writes to an external memory.'],
    ['Autoencoder', 'AE', 'Autoencoders', { layers: [L('i', 4), L('h', 2), L('m', 4)] }, '12.2', 'Squeezes the input through a bottleneck and rebuilds it: compression without labels.'],
    ['Variational autoencoder', 'VAE', 'Autoencoders', { layers: [L('i', 4), L('p', 2), L('m', 4)] }, '12.2', 'The bottleneck is a probability distribution, so you can sample new data from it.'],
    ['Denoising autoencoder', 'DAE', 'Autoencoders', { layers: [L('n', 4), L('h', 3), L('m', 4)] }, '12.2', 'Learns to rebuild the clean input from a noisy one: the seed of diffusion models.'],
    ['Sparse autoencoder', 'SAE', 'Autoencoders', { layers: [L('i', 2), L('h', 5), L('m', 2)] }, null, 'A wide hidden layer with few units active at once; used today to find readable features inside large language models.'],
    ['Hopfield network', 'HN', 'Energy-based', { circle: ['b'] }, null, 'Every neuron is connected to every other; the network settles into a stored memory.'],
    ['Boltzmann machine', 'BM', 'Energy-based', { circle: ['b', 'p'] }, null, 'A random (stochastic) Hopfield network with hidden units.'],
    ['Restricted Boltzmann machine', 'RBM', 'Energy-based', { layers: [L('b', 4), L('p', 3)] }, null, 'Connections only between the visible and the hidden layer, which makes it trainable.'],
    ['Deep belief network', 'DBN', 'Energy-based', { layers: [L('b', 4), L('p', 3), L('p', 3), L('o', 2)] }, null, 'Stacked restricted Boltzmann machines trained layer by layer; part of the 2006 deep learning revival (1.2).'],
    ['Self-organizing map', 'SOM', 'Energy-based', 'som', null, 'Kohonen\'s grid of neurons that arranges itself to mirror the data, without labels.'],
    ['Generative adversarial network', 'GAN', 'Generative', 'gan', '12.3', 'A generator and a discriminator trained against each other.'],
    ['Diffusion model', 'DDPM', 'Generative', 'diff', '12.4', 'Learns to remove noise step by step, turning noise into data.', true],
    ['Transformer', 'AN', 'Attention', 'tf', '11.5', 'Every token attends to every other token. The basis of large language models.'],
    ['Vision transformer', 'ViT', 'Attention', 'vit', '13.1', 'Cuts an image into patches and treats them like tokens.', true],
    ['Mixture of experts', 'MoE', 'Attention', 'moe', '11.13', 'A router sends each token to a few expert networks out of many.', true],
    ['State-space model', 'SSM', 'Attention', 'ssm', '11.13', 'A recurrent state, updated in a way that also trains in parallel, as in Mamba.', true],
    ['Graph neural network', 'GNN', 'Graphs and physics', 'gnn', '9.3', 'Nodes pass messages to their neighbors on a graph.', true],
    ['Physics-informed network', 'PINN', 'Graphs and physics', 'pinn', '9.4', 'A network trained on data and on how badly it breaks a physical law.', true]
  ];
  const FAM = ['Feedforward', 'Convolutional', 'Recurrent', 'Autoencoders', 'Energy-based', 'Generative', 'Attention', 'Graphs and physics'];
  const FC = { Feedforward: 'green', Convolutional: 'rose', Recurrent: 'purple', Autoencoders: 'orange', 'Energy-based': 'gold', Generative: 'teal', Attention: 'blue', 'Graphs and physics': 'slate' };
  W.c6zoolib = { ZOO, FAM };
  if (typeof document === 'undefined') return;

  const V = n => `var(--p-${n})`, S = n => `var(--p-${n}-soft)`;
  const f1 = n => +(+n).toFixed(1);
  const R = i => { const x = Math.sin(i * 12.9898 + 78.233) * 43758.5453; return x - Math.floor(x); };
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const reduced = () => (root.GD && root.GD.reducedMotion) ? root.GD.reducedMotion() : false;
  let uid = 0;

  let styled = false;
  function style() {
    if (styled) return; styled = true;
    const st = document.createElement('style');
    st.textContent = `
.c6b-fig { padding: .5em .6em .2em; }
.c6b-fig svg { display: block; width: 100%; height: auto; max-height: 15em; }
.c6b-fig svg text { font-family: var(--ui); }
.c6b-keys { display: grid; grid-template-columns: repeat(5, 1fr); gap: .45em; padding: .2em .6em .5em; background: none !important; }
.c6b-key { border: 1.5px solid var(--c); background: var(--cs); border-radius: .6em; padding: .45em .5em; text-align: center; font-size: .82em; line-height: 1.3; transition: opacity .35s; }
.c6b-key b { display: block; color: var(--c); }
.c6b-key span { display: block; color: var(--ink-2); font-size: .9em; margin-top: .15em; }
.c6b-key i { font-style: normal; color: var(--c); }
.c6b-fade .c6b-dim { opacity: .2; transition: opacity .35s; }
.c6b-fade .c6b-dim.lit { opacity: 1; }
.c6b-dim { transition: opacity .35s; }
.c6b-bar { display: flex; align-items: center; gap: .5em; padding: .5em .7em; flex-wrap: wrap; }
.c6b-cap { flex: 1; min-width: 14em; min-height: 2.7em; font-size: .9em; line-height: 1.35; }
@media (max-width: 640px) { .c6b-keys { grid-template-columns: repeat(2, 1fr); } }
.c6z-tabs { display: flex; flex-wrap: wrap; gap: .3em; padding: .5em .6em; }
.c6z-tabs button { font: 600 .78em var(--ui); padding: .3em .75em; border-radius: 999px; border: 1.5px solid var(--c); background: var(--surface); color: var(--c); cursor: pointer; }
.c6z-tabs button[aria-pressed="true"] { background: var(--c); color: var(--surface); }
.c6z-body { display: grid; grid-template-columns: 1.15fr 1fr; gap: .8em; padding: .3em .6em .7em; height: 18em; background: none !important; }
.c6z-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: .4em; align-content: start; }
.c6z-tile { border: 1.5px solid var(--line); border-radius: .5em; background: var(--surface); padding: .2em .2em .25em; cursor: pointer; font: 700 .74em var(--ui); color: var(--ink); text-align: center; }
.c6z-tile svg { display: block; width: 100%; height: auto; }
.c6z-tile.off { color: var(--ink-2); font-weight: 600; }
.c6z-tile[aria-pressed="true"] { border-color: var(--c); box-shadow: 0 0 0 2px var(--cs); }
.c6z-det { background: var(--surface); border: 1.5px solid var(--c); border-radius: .6em; padding: .55em .8em; display: flex; flex-direction: column; gap: .25em; overflow: hidden; }
.c6z-det .fam { font: 600 .7em var(--head); letter-spacing: .12em; text-transform: uppercase; color: var(--c); }
.c6z-det h4 { margin: 0; font: 700 1.02em/1.25 var(--ui); color: var(--ink); }
.c6z-det svg { width: 100%; height: auto; max-height: 8.5em; }
.c6z-det .ln { margin: 0; font: .86em/1.4 var(--ui); color: var(--ink); }
.c6z-det .go { font: 700 .82em var(--ui); }
.c6z-det .go a { color: var(--p-green); }
.c6z-det .go span { color: var(--ink-2); font-weight: 600; }
.c6z-det .nw { font: 600 .74em var(--ui); color: var(--p-blue); }
@media (max-width: 720px) { .c6z-body { grid-template-columns: 1fr; height: auto; } .c6z-det { min-height: 17em; } }
`;
    document.head.appendChild(st);
  }

  /* =====================================================================
     c6bio: a real neuron and an artificial one
     ===================================================================== */
  // biological neuron with its soma at (cx, cy), scale s, axon length len
  function bio(cx, cy, s, len) {
    let seed = 1;
    const rnd = () => R(seed++);
    const dend = [], tips = [];
    let d = '';
    function branch(x, y, ang, Lb, w, depth, path) {
      const x2 = x + Math.cos(ang) * Lb, y2 = y + Math.sin(ang) * Lb;
      const mx = (x + x2) / 2 + Math.cos(ang + 1.57) * Lb * 0.12 * (rnd() - 0.5), my = (y + y2) / 2 + Math.sin(ang + 1.57) * Lb * 0.12 * (rnd() - 0.5);
      d += `<path d="M${f1(x)} ${f1(y)}Q${f1(mx)} ${f1(my)} ${f1(x2)} ${f1(y2)}" stroke-width="${f1(w)}"/>`;
      const p = path.concat([[x2, y2]]);
      if (depth === 0) { dend.push(p.slice().reverse()); tips.push([x2, y2]); return; }
      const k = depth > 1 ? 2 : 2 + (rnd() < 0.4 ? 1 : 0);
      for (let i = 0; i < k; i++) branch(x2, y2, ang + (i - (k - 1) / 2) * 0.62 + (rnd() - 0.5) * 0.25, Lb * 0.68, w * 0.62, depth - 1, p);
    }
    [-2.35, -2.9, 2.8, 2.25, -1.85, 1.8].forEach(a => branch(cx + Math.cos(a) * 26 * s, cy + Math.sin(a) * 26 * s, a, 56 * s, 6.5 * s, 2, [[cx, cy]]));
    const ax0 = cx + 30 * s, ax1 = cx + len * s, axon = [];
    for (let x = ax0; x <= ax1; x += 4) axon.push([x, cy + 10 * s * Math.sin((x - ax0) / (52 * s))]);
    const pd = pts => 'M' + pts.map(p => f1(p[0]) + ' ' + f1(p[1])).join('L');
    let my = '';
    const segs = 6, segL = (ax1 - ax0 - 40 * s) / segs;
    for (let i = 0; i < segs; i++) {
      const xa = ax0 + 22 * s + i * segL, xb = xa + segL * 0.78, pts = axon.filter(p => p[0] >= xa && p[0] <= xb);
      if (pts.length > 1) my += `<path d="${pd(pts)}" stroke-width="${f1(15 * s)}"/>`;
    }
    const end = axon[axon.length - 1], terms = [];
    let td = '';
    [-0.75, -0.3, 0.15, 0.6, 1.0].forEach((a, i) => {
      const Lt = (32 + 10 * R(i + 40)) * s, x2 = end[0] + Math.cos(a) * Lt, y2 = end[1] + Math.sin(a) * Lt;
      td += `<path d="M${f1(end[0])} ${f1(end[1])}Q${f1(end[0] + Lt * 0.5)} ${f1(end[1] + Math.sin(a) * Lt * 0.2)} ${f1(x2)} ${f1(y2)}" stroke-width="${f1(3 * s)}"/>`;
      terms.push([x2, y2]);
    });
    const blob = [];
    for (let i = 0; i < 18; i++) { const a = i / 18 * 6.283, r = (30 + 5 * Math.sin(3 * a + 1) + 3 * R(i + 7)) * s; blob.push([cx + Math.cos(a) * r, cy + Math.sin(a) * r]); }
    const svg = `<g class="c6b-dim" data-p="dend" fill="none" stroke="${V('blue')}" stroke-linecap="round">${d}</g>`
      + `<g class="c6b-dim" data-p="axon"><path d="${pd(axon)}" fill="none" stroke="${V('orange')}" stroke-width="${f1(4 * s)}" stroke-linecap="round"/>`
      + `<g fill="none" stroke="${V('orange')}" stroke-opacity=".42" stroke-linecap="round">${my}</g>`
      + `<g fill="none" stroke="${V('orange')}" stroke-linecap="round">${td}</g>${terms.map(([x, y]) => `<circle cx="${f1(x)}" cy="${f1(y)}" r="${f1(4.5 * s)}" fill="${V('orange')}"/>`).join('')}</g>`
      + `<g class="c6b-dim" data-p="soma"><path d="${pd(blob)}Z" fill="${S('teal')}" stroke="${V('teal')}" stroke-width="${f1(3 * s)}" stroke-linejoin="round"/><circle cx="${f1(cx - 3 * s)}" cy="${f1(cy + 2 * s)}" r="${f1(10 * s)}" fill="${V('teal')}" opacity=".8"/></g>`
      + `<g class="c6b-dim" data-p="thr"><path d="M${f1(cx + 26 * s)} ${f1(cy - 9 * s)}L${f1(cx + 40 * s)} ${f1(cy)}L${f1(cx + 26 * s)} ${f1(cy + 9 * s)}Z" fill="${V('rose')}"/></g>`
      + `<g class="c6b-dim" data-p="syn">${tips.map(([x, y]) => `<circle cx="${f1(x)}" cy="${f1(y)}" r="${f1(4.2 * s)}" fill="${V('gold')}" stroke="var(--surface)" stroke-width="1.2"/>`).join('')}</g>`;
    return { svg, dend, axon };
  }
  // artificial neuron: inputs at x0, sum at sx, activation at ax, output to ox, all on the line cy
  function art(id, P) {
    const { x0, cy, sx, ax, ox, gap } = P, ys = [cy - gap, cy, cy + gap], serif = 'font-family:var(--serif)';
    let o = `<g class="c6b-dim" data-p="dend">${ys.map((y, i) => `<circle cx="${x0}" cy="${y}" r="24" fill="${V('blue')}"/><text x="${x0}" y="${y + 7}" text-anchor="middle" font-size="21" font-style="italic" style="fill:var(--surface);${serif}">x<tspan font-size="14" dy="5">${i + 1}</tspan></text>`).join('')}</g>`;
    o += `<g class="c6b-dim" data-p="syn">${ys.map((y, i) => { const x1 = x0 + 26, x2 = sx - 40, y2 = cy + (y - cy) * 0.28; return `<path d="M${x1} ${y}L${x2} ${f1(y2)}" stroke="${V('gold')}" stroke-width="3.2" marker-end="url(#${id}-gold)"/><text x="${f1((x1 + x2) / 2)}" y="${f1((y + y2) / 2 - 10)}" text-anchor="middle" font-size="19" font-style="italic" style="fill:${V('gold')};${serif};font-weight:700">w<tspan font-size="13" dy="5">${i + 1}</tspan></text>`; }).join('')}</g>`;
    o += `<g class="c6b-dim" data-p="soma"><circle cx="${sx}" cy="${cy}" r="38" fill="${S('teal')}" stroke="${V('teal')}" stroke-width="3"/><text x="${sx}" y="${cy + 13}" text-anchor="middle" font-size="38" style="fill:${V('teal')}">Σ</text></g>`;
    o += `<g class="c6b-dim" data-p="thr"><path d="M${sx + 38} ${cy}L${ax - 30} ${cy}" stroke="${V('rose')}" stroke-width="3" marker-end="url(#${id}-rose)"/><text x="${sx}" y="${cy + 68}" text-anchor="middle" font-size="19" font-style="italic" style="fill:${V('rose')};${serif}">+ b</text><rect x="${ax - 28}" y="${cy - 28}" width="56" height="56" rx="10" fill="${S('rose')}" stroke="${V('rose')}" stroke-width="3"/><path d="M${ax - 18} ${cy + 14}H${ax}V${cy - 14}H${ax + 18}" fill="none" stroke="${V('rose')}" stroke-width="3"/></g>`;
    o += `<g class="c6b-dim" data-p="axon"><path d="M${ax + 28} ${cy}L${ox} ${cy}" stroke="${V('orange')}" stroke-width="3.5" marker-end="url(#${id}-orange)"/><text x="${ox + 10}" y="${cy + 8}" font-size="23" font-style="italic" style="fill:${V('orange')};${serif};font-weight:700">ŷ</text></g>`;
    return o;
  }
  const PAIRS = [
    ['dend', 'blue', 'Dendrites', 'Inputs <i>x</i>₁, <i>x</i>₂, <i>x</i>₃', 'collect signals from other cells'],
    ['syn', 'gold', 'Synapses', 'Weights <i>w</i>₁, <i>w</i>₂, <i>w</i>₃', 'how strongly each signal counts'],
    ['soma', 'teal', 'Cell body', 'Weighted sum Σ', 'adds the incoming signals up'],
    ['thr', 'rose', 'Firing threshold', 'Bias <i>b</i> and activation <i>f</i>', 'fires only above a threshold'],
    ['axon', 'orange', 'Axon', 'Output <i>ŷ</i>', 'sends the result to other cells']
  ];
  const STEPS = [
    [null, 'A real neuron and an artificial one. Press <b>Next</b> to match them part by part.'],
    ['dend', '<b>1 · Dendrites</b> collect signals from other cells. In the model: the inputs x₁, x₂, x₃.'],
    ['syn', '<b>2 · Synapses</b> pass each signal on more or less strongly. In the model: the weights w₁, w₂, w₃. Learning changes them.'],
    ['soma', '<b>3 · The cell body</b> adds up everything that arrives. In the model: z = w₁x₁ + w₂x₂ + w₃x₃.'],
    ['thr', '<b>4 · The cell fires</b> only if the total passes a threshold. In the model: add the bias b, then apply the step activation f.'],
    ['axon', '<b>5 · A spike runs down the axon</b> to other cells. In the model: the output ŷ, which can feed the next neuron.'],
    ['all', '<b>Where the analogy breaks:</b> real neurons send spikes over time, each has thousands of synapses, and the brain does not learn by backpropagation. The model keeps only "weigh, add up, fire".']
  ];
  W.c6bio = function (el) {
    style();
    const id = 'c6b' + (++uid);
    const SO = [215, 160], AP = { x0: 730, cy: 160, sx: 885, ax: 995, ox: 1100, gap: 78 };
    const B = bio(SO[0], SO[1], 1.25, 245);
    const defs = `<defs>${['gold', 'rose', 'orange'].map(c => `<marker id="${id}-${c}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10z" fill="${V(c)}"/></marker>`).join('')}</defs>`;
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Explainer · A real neuron and an artificial one')}</b></div>
      <div class="c6b-fig"><svg viewBox="0 0 1200 330" role="img" aria-label="A biological neuron with dendrites, cell body, axon and synapses, next to an artificial neuron with inputs, weights, a sum, a step activation and an output. Matching parts share a color.">${defs}<g class="c6b-all">${B.svg}${art(id, AP)}<text x="300" y="322" text-anchor="middle" font-size="19" font-weight="700" style="fill:var(--ink)">A real neuron</text><text x="${AP.sx}" y="322" text-anchor="middle" font-size="19" font-weight="700" style="fill:var(--ink)">An artificial neuron</text></g><g class="c6b-fx"></g></svg></div>
      <div class="c6b-keys">${PAIRS.map(([p, c, a, b, why]) => `<div class="c6b-key c6b-dim" data-p="${p}" style="--c:${V(c)};--cs:${S(c)}"><b>${a}</b><i>↕</i><b>${b}</b><span>${why}</span></div>`).join('')}</div>
      <div class="c6b-bar"><button type="button" class="btn" data-a="prev">Previous</button><button type="button" class="btn primary" data-a="next">Next</button><button type="button" class="btn" data-a="replay">Replay</button><span class="c6b-cap" aria-live="polite"></span></div>`;
    const svg = el.querySelector('svg'), fx = el.querySelector('.c6b-fx'), cap = el.querySelector('.c6b-cap');
    const dims = [...el.querySelectorAll('.c6b-dim')];
    let step = 0, raf = 0;
    const pathPt = (pts, t) => { const n = pts.length - 1, u = Math.min(n, Math.max(0, t * n)), i = Math.min(n - 1, Math.floor(u)), r = u - i; return [pts[i][0] + (pts[i + 1][0] - pts[i][0]) * r, pts[i][1] + (pts[i + 1][1] - pts[i][1]) * r]; };
    const ys = [AP.cy - AP.gap, AP.cy, AP.cy + AP.gap];
    const some = B.dend.filter((_, i) => i % 3 === 0);
    const TRACKS = {
      dend: [...some, ...ys.map(y => [[AP.x0 - 26, y], [AP.x0, y]])],
      syn: [...some.map(p => p.slice(0, 2)), ...ys.map(y => [[AP.x0 + 26, y], [AP.sx - 40, AP.cy + (y - AP.cy) * 0.28]])],
      soma: [SO, [AP.sx, AP.cy]], thr: [[SO[0] + 40, SO[1]], [AP.ax, AP.cy]],
      axon: [B.axon, [[AP.ax + 28, AP.cy], [AP.ox, AP.cy]]]
    };
    const COL = { dend: 'blue', syn: 'gold', soma: 'teal', thr: 'rose', axon: 'orange' };
    function show(k, animate) {
      step = Math.max(0, Math.min(STEPS.length - 1, k));
      cancelAnimationFrame(raf); fx.innerHTML = '';
      const [p, text] = STEPS[step];
      cap.innerHTML = text;
      el.classList.toggle('c6b-fade', !!p && p !== 'all');
      dims.forEach(g => g.classList.toggle('lit', g.dataset.p === p));
      el.querySelector('[data-a=prev]').disabled = step === 0;
      el.querySelector('[data-a=next]').disabled = step === STEPS.length - 1;
      if (!p || p === 'all') return;
      const tr = TRACKS[p], col = V(COL[p]), ring = p === 'soma' || p === 'thr', dur = 1700, t0 = performance.now();
      const frame = now => {
        const t = animate && !reduced() && el.offsetParent ? Math.min(1, (now - t0) / dur) : 1;
        let o = '';
        if (ring) tr.forEach(([x, y]) => (o += `<circle cx="${x}" cy="${y}" r="${f1(16 + 30 * (p === 'soma' ? t : 0.7 * t))}" fill="none" stroke="${col}" stroke-width="3" opacity="${f1(1 - 0.7 * t)}"/>`));
        else tr.forEach(pts => { const [x, y] = pathPt(pts, t); o += `<circle cx="${f1(x)}" cy="${f1(y)}" r="6" fill="${col}" stroke="var(--surface)" stroke-width="2"/>`; });
        fx.innerHTML = o;
        if (t < 1) raf = requestAnimationFrame(frame);
      };
      raf = requestAnimationFrame(frame);
    }
    el.querySelector('[data-a=next]').onclick = () => show(step + 1, true);
    el.querySelector('[data-a=prev]').onclick = () => show(step - 1, true);
    el.querySelector('[data-a=replay]').onclick = () => show(step, true);
    show(0, false);
    return { redraw() {}, onSlide() {}, play() { show(step, true); }, destroy() { cancelAnimationFrame(raf); } };
  };

  /* =====================================================================
     c6zoo: a zoo of network types
     ===================================================================== */
  const CELL = {
    i: ['blue', 'fill'], n: ['blue', 'ring-d'], b: ['gold', 'fill'], h: ['green', 'fill'], p: ['teal', 'dot'], s: ['slate', 'fill'],
    r: ['purple', 'ring2'], l: ['purple', 'fill'], g: ['purple', 'sq'], k: ['rose', 'fill'], c: ['rose', 'ring'],
    a: ['gold', 'ring'], o: ['orange', 'fill'], m: ['orange', 'ring']
  };
  function cell(x, y, r, t, gray) {
    const [c, st] = CELL[t], col = gray ? 'var(--ink-2)' : V(c), soft = gray ? 'var(--sunk)' : S(c), X = f1(x), Y = f1(y);
    if (st === 'fill') return `<circle cx="${X}" cy="${Y}" r="${r}" fill="${col}" stroke="var(--surface)" stroke-width="1"/>`;
    if (st === 'ring') return `<circle cx="${X}" cy="${Y}" r="${r}" fill="${soft}" stroke="${col}" stroke-width="2"/>`;
    if (st === 'ring-d') return `<circle cx="${X}" cy="${Y}" r="${r}" fill="${soft}" stroke="${col}" stroke-width="2" stroke-dasharray="2 1.5"/>`;
    if (st === 'ring2') return `<circle cx="${X}" cy="${Y}" r="${r}" fill="${soft}" stroke="${col}" stroke-width="1.6"/><circle cx="${X}" cy="${Y}" r="${f1(r * 0.5)}" fill="none" stroke="${col}" stroke-width="1.4"/>`;
    if (st === 'dot') return `<circle cx="${X}" cy="${Y}" r="${r}" fill="${col}" stroke="var(--surface)" stroke-width="1"/><circle cx="${X}" cy="${Y}" r="${f1(r * 0.38)}" fill="var(--surface)"/>`;
    return `<circle cx="${X}" cy="${Y}" r="${r}" fill="${col}" stroke="var(--surface)" stroke-width="1"/><rect x="${f1(x - r * 0.4)}" y="${f1(y - r * 0.4)}" width="${f1(r * 0.8)}" height="${f1(r * 0.8)}" fill="var(--surface)"/>`;
  }
  const ln = (a, b, op, w) => `<line x1="${f1(a[0])}" y1="${f1(a[1])}" x2="${f1(b[0])}" y2="${f1(b[1])}" stroke="var(--ink-2)" stroke-opacity="${op || 0.35}" stroke-width="${f1(w || 0.8)}"/>`;
  function layered(spec, Wd, H, gray, sc) {
    sc = sc || 1;
    if (spec.circle) {
      const n = 6, pts = Array.from({ length: n }, (_, i) => { const a = i / n * 6.283 - 1.57; return [Wd / 2 + Math.cos(a) * Math.min(Wd, H) * 0.36, H / 2 + Math.sin(a) * Math.min(Wd, H) * 0.36, spec.circle[i % spec.circle.length]]; });
      let e = ''; pts.forEach((a, i) => pts.forEach((b, j) => { if (j > i) e += ln(a, b, 0.3, 0.8 * sc); }));
      return e + pts.map(([x, y, t]) => cell(x, y, 5.6 * sc, t, gray)).join('');
    }
    const ls = spec.layers, nL = ls.length, r = Math.min(6.2, H / (Math.max(...ls.map(l => l.length)) * 2.6)) * sc;
    const pos = ls.map((l, i) => l.map((t, j) => [Wd * (i + 0.5) / nL, H * (j + 0.5) / l.length, t]));
    let e = '';
    if (spec.conn === 'rand') {
      for (let i = 0; i < nL - 1; i++) pos[i].forEach((a, j) => pos[i + 1].forEach((b, k) => { if (R(i * 31 + j * 7 + k * 3 + 5) < 0.42) e += ln(a, b, 0.35, 0.8 * sc); }));
      const mid = pos.slice(1, -1).flat(); mid.forEach((a, i) => mid.forEach((b, j) => { if (j > i && R(i * 13 + j * 17 + 2) < 0.22) e += ln(a, b, 0.3, 0.8 * sc); }));
    } else {
      for (let i = 0; i < nL - 1; i++) pos[i].forEach((a, j) => pos[i + 1].forEach((b, k) => {
        if (spec.conn === 'local' && i < (spec.localN || 2) && Math.abs(j / pos[i].length - k / pos[i + 1].length) > 0.34) return;
        e += ln(a, b, 0.35, 0.8 * sc);
      }));
    }
    if (spec.skip) for (let i = 0; i + 2 < nL; i++) { const a = pos[i][0], b = pos[i + 2][0]; e += `<path d="M${f1(a[0])} ${f1(a[1] - r - 1)}Q${f1((a[0] + b[0]) / 2)} ${f1(a[1] - r - 14 * sc)} ${f1(b[0])} ${f1(b[1] - r - 1)}" fill="none" stroke="${gray ? 'var(--ink-2)' : V('green')}" stroke-width="${f1(1.3 * sc)}"/>`; }
    return e + pos.flat().map(([x, y, t]) => cell(x, y, r, t, gray)).join('');
  }
  const box = (x, y, w, h, c, t, gray, fs) => `<rect x="${f1(x)}" y="${f1(y)}" width="${f1(w)}" height="${f1(h)}" rx="4" fill="${gray ? 'var(--sunk)' : S(c)}" stroke="${gray ? 'var(--ink-2)' : V(c)}" stroke-width="1.4"/>` + (t ? `<text x="${f1(x + w / 2)}" y="${f1(y + h / 2 + (fs || 8) * 0.36)}" text-anchor="middle" font-size="${f1(fs || 8)}" style="fill:${gray ? 'var(--ink-2)' : V(c)};font-weight:700;font-family:var(--ui)">${t}</text>` : '');
  const small = (x, y, t, sc) => sc >= 1.4 ? `<text x="${f1(x)}" y="${f1(y)}" text-anchor="middle" font-size="${f1(6.5 * sc)}" style="fill:var(--ink-2);font-family:var(--ui)">${t}</text>` : '';
  const SP = {
    gan: (Wd, H, g, sc) => `<g>${layered({ layers: [L('n', 2), L('h', 3), L('m', 3)] }, Wd * 0.48, H * 0.9, g, sc)}</g><g transform="translate(${f1(Wd * 0.52)},0)">${layered({ layers: [L('m', 3), L('h', 3), L('o', 1)] }, Wd * 0.48, H * 0.9, g, sc)}</g>` + small(Wd * 0.24, H, 'generator', sc) + small(Wd * 0.76, H, 'discriminator', sc),
    diff: (Wd, H, g, sc) => {
      let o = ''; const n = 5, w = Wd / n * 0.72;
      for (let i = 0; i < n; i++) {
        const x = Wd * (i + 0.5) / n - w / 2, y = H / 2 - w / 2, q = i / (n - 1);
        o += `<rect x="${f1(x)}" y="${f1(y)}" width="${f1(w)}" height="${f1(w)}" rx="3" fill="${g ? 'var(--sunk)' : S('purple')}" stroke="${g ? 'var(--ink-2)' : V('purple')}"/>`;
        for (let k = 0; k < 14; k++) { const px = x + w * (0.5 + (R(k * 3 + i) - 0.5) * (0.3 + 0.7 * q)), py = y + w * (0.5 + (R(k * 5 + 1 + i) - 0.5) * (0.3 + 0.7 * q) + (1 - q) * 0.22 * Math.sin(k)); o += `<circle cx="${f1(Math.min(x + w - 2, Math.max(x + 2, px)))}" cy="${f1(Math.min(y + w - 2, Math.max(y + 2, py)))}" r="${f1(1.3 * sc)}" fill="${g ? 'var(--ink-2)' : V('purple')}"/>`; }
        if (i < n - 1) o += `<path d="M${f1(x + w + 1)} ${f1(H / 2 + w / 2 + 6)}Q${f1(x + w + (Wd / n - w) / 2)} ${f1(H / 2 + w / 2 + 12)} ${f1(x + Wd / n - 1)} ${f1(H / 2 + w / 2 + 6)}" fill="none" stroke="${g ? 'var(--ink-2)' : V('orange')}" stroke-width="${f1(1.2 * sc)}"/>`;
      }
      return o + small(Wd / 2, H / 2 - Wd / n * 0.36 - 4, 'data ← noise, one small step at a time', sc);
    },
    tf: (Wd, H, g, sc) => {
      const n = 5, xa = Wd * 0.14, xb = Wd * 0.5, xc = Wd * 0.86, r = 5.4 * sc, y = j => H * (j + 0.5) / n; let o = '';
      for (let j = 0; j < n; j++) for (let k = 0; k < n; k++) o += `<line x1="${f1(xa)}" y1="${f1(y(j))}" x2="${f1(xb)}" y2="${f1(y(k))}" stroke="${g ? 'var(--ink-2)' : V('gold')}" stroke-opacity="${f1(0.15 + 0.7 * R(j * 5 + k))}" stroke-width="${f1(1.3 * sc)}"/>`;
      for (let j = 0; j < n; j++) o += ln([xb, y(j)], [xc, y(j)], 0.4, 0.8 * sc);
      for (let j = 0; j < n; j++) o += cell(xa, y(j), r, 'i', g) + cell(xb, y(j), r, 'a', g) + cell(xc, y(j), r, 'h', g);
      return o;
    },
    vit: (Wd, H, g, sc) => {
      let o = ''; const gs = Math.min(Wd * 0.32, H * 0.8), x0 = Wd * 0.04, y0 = (H - gs) / 2, c = gs / 3;
      for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) { const cc = ['blue', 'teal', 'green'][(i + j) % 3]; o += `<rect x="${f1(x0 + j * c + 1)}" y="${f1(y0 + i * c + 1)}" width="${f1(c - 2)}" height="${f1(c - 2)}" rx="2" fill="${g ? 'var(--sunk)' : S(cc)}" stroke="${g ? 'var(--ink-2)' : V(cc)}"/>`; }
      return o + `<g transform="translate(${f1(Wd * 0.42)},0)">${SP.tf(Wd * 0.58, H, g, sc)}</g>`;
    },
    moe: (Wd, H, g, sc) => {
      let o = cell(Wd * 0.08, H / 2, 5.4 * sc, 'i', g) + box(Wd * 0.16, H / 2 - 9 * sc, Wd * 0.2, 18 * sc, 'gold', 'router', g, 7 * sc);
      for (let k = 0; k < 4; k++) {
        const y = H * (k + 0.5) / 4, on = k === 1 || k === 2;
        o += `<line x1="${f1(Wd * 0.36)}" y1="${f1(H / 2)}" x2="${f1(Wd * 0.48)}" y2="${f1(y)}" stroke="${on && !g ? V('gold') : 'var(--ink-2)'}" stroke-opacity="${on ? 0.9 : 0.25}" stroke-width="${f1((on ? 1.8 : 0.9) * sc)}"/>`;
        o += box(Wd * 0.48, y - 7 * sc, Wd * 0.26, 14 * sc, on ? 'green' : 'slate', 'expert', g || !on, 6.5 * sc) + ln([Wd * 0.74, y], [Wd * 0.86, H / 2], on ? 0.7 : 0.2, 0.9 * sc);
      }
      return o + cell(Wd * 0.91, H / 2, 5.4 * sc, 'o', g);
    },
    ssm: (Wd, H, g, sc) => {
      let o = ''; const n = 5, r = 5.4 * sc;
      for (let i = 0; i < n; i++) {
        const x = Wd * (i + 0.5) / n;
        o += ln([x, H * 0.82], [x, H * 0.5], 0.45, 0.9 * sc) + ln([x, H * 0.5], [x, H * 0.18], 0.45, 0.9 * sc);
        if (i < n - 1) o += `<line x1="${f1(x)}" y1="${f1(H * 0.5)}" x2="${f1(Wd * (i + 1.5) / n)}" y2="${f1(H * 0.5)}" stroke="${g ? 'var(--ink-2)' : V('purple')}" stroke-width="${f1(2 * sc)}"/>`;
      }
      for (let i = 0; i < n; i++) { const x = Wd * (i + 0.5) / n; o += cell(x, H * 0.82, r, 'i', g) + cell(x, H * 0.5, r, 'g', g) + cell(x, H * 0.18, r, 'o', g); }
      return o + small(Wd * 0.3, H * 0.5 - 9 * sc, 'state', sc);
    },
    gnn: (Wd, H, g, sc) => {
      const P = [[0.18, 0.3], [0.42, 0.16], [0.66, 0.3], [0.3, 0.66], [0.56, 0.62], [0.82, 0.7], [0.12, 0.86]].map(([x, y]) => [x * Wd, y * H]);
      let o = '';
      [[0, 1], [1, 2], [0, 3], [1, 4], [3, 4], [2, 4], [4, 5], [3, 6], [2, 5]].forEach(([a, b]) => (o += ln(P[a], P[b], 0.5, 1.2 * sc)));
      [3, 1, 2, 5].forEach(a => { const [x1, y1] = P[a], [x2, y2] = P[4]; o += `<circle cx="${f1(x1 + (x2 - x1) * 0.55)}" cy="${f1(y1 + (y2 - y1) * 0.55)}" r="${f1(2.2 * sc)}" fill="${g ? 'var(--ink-2)' : V('gold')}"/>`; });
      return o + P.map(([x, y], i) => cell(x, y, 6 * sc, i === 4 ? 'o' : 'h', g)).join('');
    },
    pinn: (Wd, H, g, sc) => `<g>${layered({ layers: [L('i', 2), L('h', 3), L('h', 3), L('o', 1)] }, Wd * 0.6, H, g, sc)}</g>` + box(Wd * 0.66, H * 0.12, Wd * 0.32, H * 0.3, 'rose', 'data', g, 7 * sc) + box(Wd * 0.66, H * 0.58, Wd * 0.32, H * 0.3, 'teal', 'physics', g, 7 * sc) + ln([Wd * 0.53, H / 2], [Wd * 0.66, H * 0.27], 0.6, 1 * sc) + ln([Wd * 0.53, H / 2], [Wd * 0.66, H * 0.73], 0.6, 1 * sc),
    ntm: (Wd, H, g, sc) => `<g>${layered({ layers: [L('i', 3), L('r', 3), L('o', 2)] }, Wd * 0.62, H, g, sc)}</g>` + box(Wd * 0.7, H * 0.12, Wd * 0.26, H * 0.76, 'purple', '', g)
      + Array.from({ length: 4 }, (_, i) => `<line x1="${f1(Wd * 0.7)}" y1="${f1(H * (0.12 + 0.152 * (i + 1)))}" x2="${f1(Wd * 0.96)}" y2="${f1(H * (0.12 + 0.152 * (i + 1)))}" stroke="${g ? 'var(--ink-2)' : V('purple')}" stroke-opacity=".6"/>`).join('')
      + `<line x1="${f1(Wd * 0.41)}" y1="${f1(H / 2)}" x2="${f1(Wd * 0.7)}" y2="${f1(H * 0.4)}" stroke="${g ? 'var(--ink-2)' : V('purple')}" stroke-dasharray="3 2"/>` + small(Wd * 0.83, H, 'memory', sc),
    caps: (Wd, H, g, sc) => {
      const cols = [[3, 'i'], [3, 'k'], [2, 'g'], [2, 'o']]; let o = '';
      for (let j = 0; j < 2; j++) { const x = Wd * 2.5 / 4, y = H * (j + 0.5) / 2; o += `<rect x="${f1(x - 10 * sc)}" y="${f1(y - 7 * sc)}" width="${f1(20 * sc)}" height="${f1(14 * sc)}" rx="${f1(7 * sc)}" fill="none" stroke="${g ? 'var(--ink-2)' : V('purple')}" stroke-width="1.4"/>`; }
      return layered({ layers: cols.map(([n, t]) => L(t, n)) }, Wd, H, g, sc) + o;
    },
    som: (Wd, H, g, sc) => {
      let o = ''; const n = 4, s = Math.min(Wd, H) * 0.8 / n, x0 = (Wd - s * (n - 1)) / 2 + Wd * 0.1, y0 = (H - s * (n - 1)) / 2;
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { const x = x0 + j * s, y = y0 + i * s; if (j < n - 1) o += ln([x, y], [x + s, y], 0.4, 0.8 * sc); if (i < n - 1) o += ln([x, y], [x, y + s], 0.4, 0.8 * sc); }
      o += `<line x1="${f1(Wd * 0.1 + 6)}" y1="${f1(H / 2)}" x2="${f1(x0 + 2 * s - 6)}" y2="${f1(y0 + s)}" stroke="${g ? 'var(--ink-2)' : V('blue')}" stroke-dasharray="3 2"/>`;
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) o += cell(x0 + j * s, y0 + i * s, 4.6 * sc, i === 1 && j === 2 ? 'o' : 'h', g);
      return o + cell(Wd * 0.1, H / 2, 5 * sc, 'i', g);
    }
  };
  const diagram = (z, Wd, H, sc) => typeof z[3] === 'string' ? SP[z[3]](Wd, H, !z[4], sc || 1) : layered(z[3], Wd, H, !z[4], sc);
  const pidHash = pid => '#lecture-' + pid.replace('.', '-');

  W.c6zoo = function (el) {
    style();
    let fam = FAM[0], sel = 0;
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Explainer · A zoo of network types')}</b><span class="mini">color: taught in this course · grey: good to know</span></div>
      <div class="c6z-tabs" role="group" aria-label="Network families">${FAM.map(f => `<button type="button" data-f="${esc(f)}" style="--c:${V(FC[f])}">${esc(f)}</button>`).join('')}</div>
      <div class="c6z-body"><div class="c6z-grid"></div><div class="c6z-det" aria-live="polite"></div></div>`;
    const grid = el.querySelector('.c6z-grid'), det = el.querySelector('.c6z-det');
    el.querySelectorAll('.c6z-tabs button').forEach(b => (b.onclick = () => { fam = b.dataset.f; sel = ZOO.findIndex(z => z[2] === fam); paint(); }));
    function paint() {
      el.querySelectorAll('.c6z-tabs button').forEach(b => b.setAttribute('aria-pressed', b.dataset.f === fam));
      const c = V(FC[fam]), cs = S(FC[fam]);
      grid.innerHTML = ZOO.map((z, i) => [z, i]).filter(([z]) => z[2] === fam).map(([z, i]) => `<button type="button" class="c6z-tile${z[4] ? '' : ' off'}" data-i="${i}" aria-pressed="${i === sel}" style="--c:${c};--cs:${cs}" title="${esc(z[0])}"><svg viewBox="0 0 120 72" aria-hidden="true"><g transform="translate(4,4)">${diagram(z, 112, 64)}</g></svg>${esc(z[1])}</button>`).join('');
      grid.querySelectorAll('.c6z-tile').forEach(t => (t.onclick = () => { sel = +t.dataset.i; paint(); }));
      const z = ZOO[sel];
      det.style.setProperty('--c', c);
      det.innerHTML = `<span class="fam">${esc(z[2])}</span><h4>${esc(z[0])} (${esc(z[1])})</h4><svg viewBox="0 0 300 160" role="img" aria-label="Node diagram of a ${esc(z[0])}"><g transform="translate(6,6)">${diagram(z, 288, 148, 1.6)}</g></svg><div class="ln">${esc(z[5])}</div>`
        + `<div class="go">${z[4] ? `<a href="${pidHash(z[4])}">Taught in ${z[4]} →</a>` : '<span>Not taught in this course; good to know</span>'}${z[6] ? ' <span class="nw">· newer than the 2016 chart</span>' : ''}</div>`;
    }
    paint();
    return { redraw() {}, onSlide() {}, destroy() {} };
  };
})();
