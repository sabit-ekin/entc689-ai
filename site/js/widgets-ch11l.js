/* Chapter 11 (Transformers and large language models), twelfth widget file: Section 11.12 (a tiny GPT from scratch).
   c11lib12   a complete character-level GPT in plain JavaScript, also run by tools/figures/fig1112.js (with node) to check it:
              TEXT       the story of 11.9 (too little text: the model memorizes it); chars, encode, decode
              langSample the toy language of 11.7, the main training text (SETS.lang); langEntropy, its exact entropy
              GPT        token and position embeddings, L pre-norm blocks (multi-head causal self-attention, a GELU MLP),
                         a final layer norm and an output layer; forward and backward by hand; Adam
              bigram     the character-bigram baseline (counts with add-one smoothing)
*/
(function () {
  'use strict';
  const root = typeof window !== 'undefined' ? window : globalThis;
  const W = (root.Widgets = root.Widgets || {});

  function rng(seed) {
    let a = seed >>> 0;
    return () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  }
  function gauss(u) { let a = u(); while (a <= 1e-12) a = u(); return Math.sqrt(-2 * Math.log(a)) * Math.cos(2 * Math.PI * u()); }

  /* ---------------- the data: the story of 11.9, one character per token ---------------- */
  const TEXT = 'the cat sat on the mat . the dog sat on the rug . the cat saw a bird in the garden . the bird sang a song . ' +
    'the dog ran to the park . a girl threw a ball in the park . the dog caught the ball . the cat sat on the fence . ' +
    'the sun was warm on the porch . the cat slept on the porch . a boy read a book in the garden . the girl gave the dog a bone . ' +
    'the bird flew over the house . the house was quiet at night . the dog barked at the cat .';
  /* the toy language of 11.7: "the A V P the X ." with fixed word probabilities; any amount of text can be sampled */
  const ANIM = [['cat', 0.4], ['dog', 0.3], ['bird', 0.2], ['fox', 0.1]];
  const VERB = [['sat', 'on', 0.5], ['ran', 'to', 0.25], ['looked', 'at', 0.25]];
  const PLACE = [['mat', 0.25], ['tree', 0.25], ['house', 0.25], ['road', 0.25]];
  function langSample(n, seed) {
    const u = rng(seed), out = [];
    const pick = rows => { let r = u(), k = 0; for (; k < rows.length - 1; k++) { r -= rows[k][rows[k].length - 1]; if (r < 0) break; } return rows[k]; };
    for (let i = 0; i < n; i++) { const a = pick(ANIM), v = pick(VERB), x = pick(PLACE); out.push(`the ${a[0]} ${v[0]} ${v[1]} the ${x[0]} .`); }
    return out.join(' ') + ' ';
  }
  // the entropy of the language in nats per character: the choices per sentence spread over its average length (with the space after it)
  function langEntropy() {
    const H = rows => rows.reduce((s, r) => s - r[r.length - 1] * Math.log(r[r.length - 1]), 0);
    const E = (rows, f) => rows.reduce((s, r) => s + r[r.length - 1] * f(r), 0);
    const len = 'the '.length * 2 + ' . '.length + E(ANIM, r => r[0].length + 1) + E(VERB, r => r[0].length + r[1].length + 2) + E(PLACE, r => r[0].length);
    return { perSentence: H(ANIM) + H(VERB) + H(PLACE), chars: len, perChar: (H(ANIM) + H(VERB) + H(PLACE)) / len };
  }

  const CHARS = Array.from(new Set(TEXT + langSample(200, 1))).sort();
  const STOI = {}; CHARS.forEach((c, i) => { STOI[c] = i; });
  const encode = s => Array.from(s).filter(c => c in STOI).map(c => STOI[c]);
  const decode = ix => ix.map(i => CHARS[i]).join('');
  const DATA = encode(TEXT);

  /* ---------------- small dense helpers on Float64Array (row-major) ---------------- */
  // C[n x q] = A[n x p] B[p x q] (+ bias)
  function mm(A, B, n, p, q, bias) {
    const C = new Float64Array(n * q);
    for (let i = 0; i < n; i++) {
      const ci = i * q;
      if (bias) for (let j = 0; j < q; j++) C[ci + j] = bias[j];
      for (let k = 0; k < p; k++) {
        const a = A[i * p + k]; if (a === 0) continue;
        const bk = k * q;
        for (let j = 0; j < q; j++) C[ci + j] += a * B[bk + j];
      }
    }
    return C;
  }
  // given dC: dA = dC B^T (returned), dB += A^T dC, dbias += sum of rows of dC
  function mmBack(dC, A, B, n, p, q, dB, dbias) {
    const dA = new Float64Array(n * p);
    for (let i = 0; i < n; i++) {
      const ci = i * q;
      for (let k = 0; k < p; k++) {
        const bk = k * q; let s = 0; const a = A[i * p + k];
        for (let j = 0; j < q; j++) { const g = dC[ci + j]; s += g * B[bk + j]; dB[bk + j] += a * g; }
        dA[i * p + k] = s;
      }
      if (dbias) for (let j = 0; j < q; j++) dbias[j] += dC[ci + j];
    }
    return dA;
  }
  const EPS = 1e-5;
  function lnFwd(X, n, d, g, b) {
    const Y = new Float64Array(n * d), XH = new Float64Array(n * d), R = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      let m = 0; for (let j = 0; j < d; j++) m += X[i * d + j]; m /= d;
      let v = 0; for (let j = 0; j < d; j++) { const e = X[i * d + j] - m; v += e * e; } v /= d;
      const r = 1 / Math.sqrt(v + EPS); R[i] = r;
      for (let j = 0; j < d; j++) { const xh = (X[i * d + j] - m) * r; XH[i * d + j] = xh; Y[i * d + j] = xh * g[j] + b[j]; }
    }
    return { Y, XH, R };
  }
  function lnBack(dY, c, n, d, g, dg, db) {
    const dX = new Float64Array(n * d);
    for (let i = 0; i < n; i++) {
      let s1 = 0, s2 = 0;
      for (let j = 0; j < d; j++) {
        const dy = dY[i * d + j], xh = c.XH[i * d + j];
        dg[j] += dy * xh; db[j] += dy;
        const dxh = dy * g[j]; s1 += dxh; s2 += dxh * xh;
      }
      s1 /= d; s2 /= d;
      for (let j = 0; j < d; j++) dX[i * d + j] = c.R[i] * (dY[i * d + j] * g[j] - s1 - c.XH[i * d + j] * s2);
    }
    return dX;
  }
  const GC = Math.sqrt(2 / Math.PI);
  const gelu = z => 0.5 * z * (1 + Math.tanh(GC * (z + 0.044715 * z * z * z)));
  function geluGrad(z) {
    const th = Math.tanh(GC * (z + 0.044715 * z * z * z));
    return 0.5 * (1 + th) + 0.5 * z * (1 - th * th) * GC * (1 + 3 * 0.044715 * z * z);
  }

  /* ---------------- the model ---------------- */
  // cfg: V vocabulary, T context, d width, H heads, L blocks, F MLP width; mask false lets every token see the future (for the "no mask" experiment)
  function GPT(cfg, seed) {
    const c = Object.assign({ V: CHARS.length, T: 16, d: 32, H: 2, L: 1, F: 128, mask: true }, cfg);
    const u = rng(seed == null ? 1 : seed), P = [], by = {};
    function add(name, shape, init) {
      const n = shape.reduce((a, b) => a * b, 1), w = new Float64Array(n);
      for (let i = 0; i < n; i++) w[i] = init === 'one' ? 1 : init === 'zero' ? 0 : init * gauss(u);
      const p = { name, shape, w, g: new Float64Array(n), m: new Float64Array(n), v: new Float64Array(n) };
      P.push(p); by[name] = p; return p;
    }
    const sd = 0.02, sp = 0.02 / Math.sqrt(2 * c.L);
    add('wte', [c.V, c.d], sd); add('wpe', [c.T, c.d], sd);
    for (let l = 0; l < c.L; l++) {
      add(`h${l}.ln1.g`, [c.d], 'one'); add(`h${l}.ln1.b`, [c.d], 'zero');
      add(`h${l}.wq`, [c.d, c.d], 1 / Math.sqrt(c.d)); add(`h${l}.wk`, [c.d, c.d], 1 / Math.sqrt(c.d)); add(`h${l}.wv`, [c.d, c.d], 1 / Math.sqrt(c.d));
      add(`h${l}.wo`, [c.d, c.d], sp); add(`h${l}.bo`, [c.d], 'zero');
      add(`h${l}.ln2.g`, [c.d], 'one'); add(`h${l}.ln2.b`, [c.d], 'zero');
      add(`h${l}.w1`, [c.d, c.F], 1 / Math.sqrt(c.d)); add(`h${l}.b1`, [c.F], 'zero');
      add(`h${l}.w2`, [c.F, c.d], sp); add(`h${l}.b2`, [c.d], 'zero');
    }
    add('lnf.g', [c.d], 'one'); add('lnf.b', [c.d], 'zero');
    add('wout', [c.d, c.V], sd); add('bout', [c.V], 'zero');
    const nParams = P.reduce((s, p) => s + p.w.length, 0);

    // one sequence: idx (length n <= T) -> logits [n x V] and the cache for backward
    function forward(idx) {
      const n = idx.length, d = c.d, H = c.H, hd = d / H, sc = 1 / Math.sqrt(hd);
      let X = new Float64Array(n * d);
      for (let t = 0; t < n; t++) for (let j = 0; j < d; j++) X[t * d + j] = by.wte.w[idx[t] * d + j] + by.wpe.w[t * d + j];
      const blocks = [];
      for (let l = 0; l < c.L; l++) {
        const p = k => by[`h${l}.${k}`].w, B = { X0: X };
        B.ln1 = lnFwd(X, n, d, p('ln1.g'), p('ln1.b'));
        const h = B.ln1.Y;
        B.q = mm(h, p('wq'), n, d, d); B.k = mm(h, p('wk'), n, d, d); B.v = mm(h, p('wv'), n, d, d);
        B.att = [];                                    // per head: n x n weights
        const O = new Float64Array(n * d);
        for (let hh = 0; hh < H; hh++) {
          const A = new Float64Array(n * n), o = hh * hd;
          for (let t = 0; t < n; t++) {
            const last = c.mask ? t : n - 1;
            let mx = -Infinity;
            for (let s = 0; s <= last; s++) {
              let z = 0; for (let j = 0; j < hd; j++) z += B.q[t * d + o + j] * B.k[s * d + o + j];
              z *= sc; A[t * n + s] = z; if (z > mx) mx = z;
            }
            let Z = 0;
            for (let s = 0; s <= last; s++) { const e = Math.exp(A[t * n + s] - mx); A[t * n + s] = e; Z += e; }
            for (let s = 0; s <= last; s++) A[t * n + s] /= Z;
            for (let s = 0; s <= last; s++) { const a = A[t * n + s]; for (let j = 0; j < hd; j++) O[t * d + o + j] += a * B.v[s * d + o + j]; }
          }
          B.att.push(A);
        }
        B.O = O;
        const att = mm(O, p('wo'), n, d, d, p('bo'));
        const X1 = new Float64Array(n * d); for (let i = 0; i < n * d; i++) X1[i] = X[i] + att[i];
        B.X1 = X1;
        B.ln2 = lnFwd(X1, n, d, p('ln2.g'), p('ln2.b'));
        B.Z = mm(B.ln2.Y, p('w1'), n, d, c.F, p('b1'));
        B.G = new Float64Array(n * c.F); for (let i = 0; i < n * c.F; i++) B.G[i] = gelu(B.Z[i]);
        const m = mm(B.G, p('w2'), n, c.F, d, p('b2'));
        const X2 = new Float64Array(n * d); for (let i = 0; i < n * d; i++) X2[i] = X1[i] + m[i];
        blocks.push(B); X = X2;
      }
      const lnf = lnFwd(X, n, d, by['lnf.g'].w, by['lnf.b'].w);
      const logits = mm(lnf.Y, by.wout.w, n, d, c.V, by.bout.w);
      return { idx, n, X, lnf, logits, blocks };
    }
    function probsAt(logits, t, temp) {
      const V = c.V, out = new Float64Array(V); let mx = -Infinity;
      for (let j = 0; j < V; j++) mx = Math.max(mx, logits[t * V + j] / (temp || 1));
      let Z = 0; for (let j = 0; j < V; j++) { out[j] = Math.exp(logits[t * V + j] / (temp || 1) - mx); Z += out[j]; }
      for (let j = 0; j < V; j++) out[j] /= Z;
      return out;
    }
    // mean cross-entropy of the targets; soft (optional) is a teacher's [n x V] distribution mixed in with weight alpha
    function loss(idx, tgt, soft, alpha) {
      const f = forward(idx); let L = 0;
      for (let t = 0; t < f.n; t++) {
        const pr = probsAt(f.logits, t);
        L += -Math.log(pr[tgt[t]]) * (soft ? 1 - alpha : 1);
        if (soft) for (let j = 0; j < c.V; j++) { const q = soft[t * c.V + j]; if (q > 0) L += alpha * q * Math.log(q / pr[j]); }
      }
      return L / f.n;
    }
    // forward + backward of one sequence; adds gradients (scaled by wgt) to p.g; returns the loss
    function backward(idx, tgt, wgt, soft, alpha) {
      const f = forward(idx), n = f.n, d = c.d, V = c.V, H = c.H, hd = d / H, sc = 1 / Math.sqrt(hd);
      const dlog = new Float64Array(n * V); let L = 0;
      for (let t = 0; t < n; t++) {
        const pr = probsAt(f.logits, t);
        L += -Math.log(pr[tgt[t]]) * (soft ? 1 - alpha : 1);
        for (let j = 0; j < V; j++) {
          let gj = pr[j] - (j === tgt[t] ? 1 : 0);
          if (soft) { const q = soft[t * V + j]; gj = (1 - alpha) * gj + alpha * (pr[j] - q); if (q > 0) L += alpha * q * Math.log(q / pr[j]); }
          dlog[t * V + j] = gj * wgt / n;
        }
      }
      let dX = mmBack(dlog, f.lnf.Y, by.wout.w, n, d, V, by.wout.g, by.bout.g);
      dX = lnBack(dX, f.lnf, n, d, by['lnf.g'].w, by['lnf.g'].g, by['lnf.b'].g);
      for (let l = c.L - 1; l >= 0; l--) {
        const B = f.blocks[l], p = k => by[`h${l}.${k}`];
        // MLP branch: X2 = X1 + G W2 + b2
        const dG = mmBack(dX, B.G, p('w2').w, n, c.F, d, p('w2').g, p('b2').g);
        for (let i = 0; i < n * c.F; i++) dG[i] *= geluGrad(B.Z[i]);
        const dH2 = mmBack(dG, B.ln2.Y, p('w1').w, n, d, c.F, p('w1').g, p('b1').g);
        const dX1 = lnBack(dH2, B.ln2, n, d, p('ln2.g').w, p('ln2.g').g, p('ln2.b').g);
        for (let i = 0; i < n * d; i++) dX1[i] += dX[i];
        // attention branch: X1 = X0 + O Wo + bo
        const dO = mmBack(dX1, B.O, p('wo').w, n, d, d, p('wo').g, p('bo').g);
        const dq = new Float64Array(n * d), dk = new Float64Array(n * d), dv = new Float64Array(n * d);
        for (let hh = 0; hh < H; hh++) {
          const A = B.att[hh], o = hh * hd;
          for (let t = 0; t < n; t++) {
            const last = c.mask ? t : n - 1;
            const dA = new Float64Array(last + 1); let dot = 0;
            for (let s = 0; s <= last; s++) {
              let z = 0; for (let j = 0; j < hd; j++) { z += dO[t * d + o + j] * B.v[s * d + o + j]; dv[s * d + o + j] += A[t * n + s] * dO[t * d + o + j]; }
              dA[s] = z; dot += A[t * n + s] * z;
            }
            for (let s = 0; s <= last; s++) {
              const ds = A[t * n + s] * (dA[s] - dot) * sc;
              for (let j = 0; j < hd; j++) { dq[t * d + o + j] += ds * B.k[s * d + o + j]; dk[s * d + o + j] += ds * B.q[t * d + o + j]; }
            }
          }
        }
        const h = B.ln1.Y;
        const dh = mmBack(dq, h, p('wq').w, n, d, d, p('wq').g);
        const dhk = mmBack(dk, h, p('wk').w, n, d, d, p('wk').g);
        const dhv = mmBack(dv, h, p('wv').w, n, d, d, p('wv').g);
        for (let i = 0; i < n * d; i++) dh[i] += dhk[i] + dhv[i];
        const dX0 = lnBack(dh, B.ln1, n, d, p('ln1.g').w, p('ln1.g').g, p('ln1.b').g);
        for (let i = 0; i < n * d; i++) dX0[i] += dX1[i];
        dX = dX0;
      }
      for (let t = 0; t < n; t++) for (let j = 0; j < d; j++) {
        by.wte.g[f.idx[t] * d + j] += dX[t * d + j]; by.wpe.g[t * d + j] += dX[t * d + j];
      }
      return L / n;
    }
    let step = 0;
    function adam(lr, b1, b2) {
      b1 = b1 || 0.9; b2 = b2 || 0.99; step++;
      const c1 = 1 - Math.pow(b1, step), c2 = 1 - Math.pow(b2, step);
      P.forEach(p => {
        for (let i = 0; i < p.w.length; i++) {
          const g = p.g[i];
          p.m[i] = b1 * p.m[i] + (1 - b1) * g; p.v[i] = b2 * p.v[i] + (1 - b2) * g * g;
          p.w[i] -= lr * (p.m[i] / c1) / (Math.sqrt(p.v[i] / c2) + 1e-8);
          p.g[i] = 0;
        }
      });
    }
    function zeroGrad() { P.forEach(p => p.g.fill(0)); }
    // sample n new characters after the prompt (an array of token ids), with temperature; u is a random source
    function generate(prompt, n, temp, u) {
      const out = prompt.slice();
      for (let i = 0; i < n; i++) {
        const ctx = out.slice(-c.T), f = forward(ctx), pr = probsAt(f.logits, ctx.length - 1, temp);
        let r = u(), j = 0; for (; j < c.V - 1; j++) { r -= pr[j]; if (r < 0) break; }
        out.push(j);
      }
      return out;
    }
    return { cfg: c, P, by, nParams, forward, probsAt, loss, backward, adam, zeroGrad, generate, steps: () => step };
  }

  /* ---------------- training ---------------- */
  // a run: the first `split` share of DATA trains, the rest validates; batches of B windows of length T drawn with a seeded generator
  function Trainer(cfg, opt) {
    const o = Object.assign({ seed: 1, B: 16, lr: 3e-3, split: 0.9 }, opt || {});
    const m = GPT(cfg, o.seed), T = m.cfg.T, cut = Math.floor(DATA.length * o.split);
    const train = o.train || DATA.slice(0, cut), val = o.val || DATA.slice(cut), u = rng(o.seed * 7919 + 13);
    function windowsOf(seq) {                       // every full window, for an exact loss over a split
      const w = []; for (let i = 0; i + T < seq.length; i++) w.push(i); return w;
    }
    const TW = windowsOf(train), VW = windowsOf(val);
    function evalOn(seq, starts, stride) {
      let s = 0, k = 0;
      for (let i = 0; i < starts.length; i += stride || 1) { const a = starts[i]; s += m.loss(seq.slice(a, a + T), seq.slice(a + 1, a + T + 1)); k++; }
      return k ? s / k : NaN;
    }
    function stepOnce(soft) {
      let L = 0;
      for (let b = 0; b < o.B; b++) {
        const a = TW[Math.floor(u() * TW.length)];
        const x = train.slice(a, a + T), y = train.slice(a + 1, a + T + 1);
        L += m.backward(x, y, 1 / o.B, soft ? soft(x) : null, soft ? o.alpha : 0);
      }
      m.adam(o.lr);
      return L / o.B;
    }
    return { m, o, train, val, TW, VW, stepOnce, evalTrain: s => evalOn(train, TW, s), evalVal: s => evalOn(val, VW, s) };
  }

  /* ---------------- the character-bigram baseline ---------------- */
  function bigram(seq, V) {
    V = V || CHARS.length;
    const C = []; for (let i = 0; i < V; i++) C.push(new Float64Array(V).fill(1));     // add-one smoothing
    for (let i = 0; i + 1 < seq.length; i++) C[seq[i]][seq[i + 1]] += 1;
    const Pm = C.map(r => { const z = r.reduce((a, b) => a + b, 0); return Array.from(r, v => v / z); });
    const nll = s => { let L = 0; for (let i = 0; i + 1 < s.length; i++) L -= Math.log(Pm[s[i]][s[i + 1]]); return L / (s.length - 1); };
    return { P: Pm, nll };
  }

  /* the two training texts of the widgets: the toy language (300 sentences to train, 60 new ones to validate) and the story */
  const SETS = {
    lang: { name: 'the toy language of 11.7', train: encode(langSample(300, 11)), val: encode(langSample(60, 12)) },
    story: { name: 'the story of 11.9 (436 characters)', train: DATA.slice(0, Math.floor(DATA.length * 0.9)), val: DATA.slice(Math.floor(DATA.length * 0.9)) }
  };
  // the loss over n windows spread evenly over a sequence (what the widgets plot)
  function spreadLoss(m, seq, n) {
    const T = m.cfg.T, k = seq.length - T; if (k < 1) return NaN;
    const cnt = Math.min(n, k), st = k / cnt; let s = 0;
    for (let i = 0; i < cnt; i++) { const a = Math.floor(i * st); s += m.loss(seq.slice(a, a + T), seq.slice(a + 1, a + T + 1)); }
    return s / cnt;
  }

  W.c11lib12 = { rng, TEXT, CHARS, STOI, encode, decode, DATA, langSample, langEntropy, ANIM, VERB, PLACE, GPT, Trainer, bigram, gelu, geluGrad, SETS, spreadLoss };
  if (typeof module !== 'undefined' && module.exports) module.exports = W.c11lib12;
  if (typeof document === 'undefined') return;

  /* ==================================================================== page widgets ==================================================================== */
  let uid = 0;
  const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const G = () => root.GD;
  const reduced = () => (G() && G().reducedMotion) ? G().reducedMotion() : false;
  const pal = n => `--pc:var(--p-${n});--ps:var(--p-${n}-soft)`;
  const visible = el => el.isConnected && el.getClientRects().length > 0;
  function whenSeen(el, cb) {
    if (!('IntersectionObserver' in root)) { cb(); return { disconnect() {} }; }
    const io = new IntersectionObserver(es => { if (es.some(e => e.isIntersecting)) { io.disconnect(); cb(); } }, { threshold: 0.35 });
    io.observe(el); return io;
  }
  const show = c => (c === ' ' ? '␣' : c);
  if (!document.getElementById('c11l-style')) {
    const st = document.createElement('style'); st.id = 'c11l-style';
    st.textContent = `
.c11-l.bench-b { grid-template-columns: minmax(0, 1.9fr) minmax(0, 1fr); align-items: start; }
.c11-l svg { width: 100%; height: auto; display: block; max-height: 17em; }
.c11-l .panel { display: grid; gap: .5em; }
.c11-l .metrics { margin: 0; }
.c11-l .metrics b { display: block; white-space: nowrap; overflow: hidden; }
.c11-l .say { font: 400 .82em/1.45 var(--ui); background: var(--sunk); border-radius: 8px; padding: .45em .7em; overflow: hidden; height: 4.6em; }
.c11-l .say b { color: var(--ink); }
.c11-l .say.tall { height: 9.4em; }
.c11-l .gen { font: 500 .86em/1.45 var(--mono); background: var(--sunk); border-radius: 8px; padding: .4em .7em; height: 3.1em; overflow: hidden; word-break: break-all; color: var(--ink); }
.c11-l .gen i { font: 600 .9em var(--ui); font-style: normal; color: var(--ink-2); margin-right: .4em; }
.c11-l text { font: 600 12px var(--ui); fill: var(--ink-2); }
.c11-l text.ink { fill: var(--ink); }
.c11-l text.sm { font-size: 11px; font-weight: 500; }
.c11-l text.mono { font-family: var(--mono); font-size: 13px; fill: var(--ink); }
.c11-l .pf { fill: var(--ps); stroke: var(--pc); stroke-width: 1.4; }
.c11-l .ps { stroke: var(--pc); fill: none; }
.c11-l .pd { fill: var(--pc); }
.c11-l .pt { fill: var(--pc); }
.c11-l select, .c11-l input[type=text] { font: inherit; font-size: .9em; padding: .2em .4em; border-radius: 6px; border: 1px solid var(--line); background: var(--surface); color: var(--ink); max-width: 100%; min-width: 0; }
.c11-l input[type=text] { font-family: var(--mono); width: 100%; box-sizing: border-box; }
.c11-l .sel { display: grid; grid-template-columns: auto minmax(0, 1fr); gap: .35em .6em; align-items: center; font: 500 .85em var(--ui); }
.c11-l .chips { display: flex; flex-wrap: wrap; gap: .3em; }
.c11-l .chips .btn { font-family: var(--mono); font-size: .78em; padding: .2em .5em; }
@container (max-width: 860px) { .c11-l.bench-b { grid-template-columns: minmax(0, 1fr); } }
@container (max-width: 860px) { .c11-l .say.tall { height: 6em; } }
@media (max-width: 640px) { .c11-l .say, .c11-l .say.tall { height: 7.4em; } .c11-l .gen { height: 4.6em; } }
`;
    document.head.appendChild(st);
  }

  /* ====================================================================
     c11gpt: train the tiny GPT and watch its loss and its writing
     ==================================================================== */
  W.c11gpt = function (el) {
    const n = ++uid, MAX = 1500, EVERY = 25, NEVAL = 32, HEADS = [1, 2, 4];
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Train a tiny GPT')}</b><span class="mini">one block, width 32, context 16 characters, batches of 16 windows, Adam; every gradient computed by hand in your browser</span></div>
      <div class="bench-b c11-l">
        <div><svg viewBox="0 0 560 218" role="img" aria-labelledby="c11gpt-d${n}"><desc id="c11gpt-d${n}">The loss on the training text and on new text against the training step, with the character-bigram baseline as a dashed line and, for the toy language, its entropy, the lowest loss any model can reach.</desc></svg>
          <div class="gen" aria-live="off"></div></div>
        <div class="panel">
          <div class="sel"><label for="c11gpt-s${n}">text</label><select id="c11gpt-s${n}"><option value="lang">toy language (11.7)</option><option value="story">the story (11.9)</option></select>
          <label for="c11gpt-h${n}">heads</label><select id="c11gpt-h${n}">${HEADS.map((h, i) => `<option value="${i}"${h === 2 ? ' selected' : ''}>${h} (${32 / h} wide)</option>`).join('')}</select></div>
          <label class="chk"><input type="checkbox" id="c11gpt-m${n}" checked> causal mask</label>
          <div class="btns"><button class="btn primary" type="button" data-a="play">Train</button><button class="btn" type="button" data-a="step">+10 steps</button><button class="btn" type="button" data-a="reset">Reset</button></div>
          <div class="metrics"><div><span>step</span><b class="m-s">0</b></div><div><span>training loss</span><b class="m-t">–</b></div><div><span>loss on new text</span><b class="m-v">–</b></div></div>
          <div class="say tall" aria-live="polite"></div>
        </div>
      </div>`;
    const $ = s => el.querySelector(s), svg = $('svg'), say = $('.say'), gen = $('.gen');
    const S = { s: $(`#c11gpt-s${n}`), h: $(`#c11gpt-h${n}`), m: $(`#c11gpt-m${n}`) };
    const H = langEntropy().perChar;
    let tr = null, hist = [], sample = '', raf = 0, busy = false, base = 0, set = null;
    function build() {
      set = SETS[S.s.value];
      tr = Trainer({ H: HEADS[+S.h.value], mask: S.m.checked }, { train: set.train, val: set.val, seed: 1 });
      base = bigram(set.train).nll(set.val);
      hist = []; record();
    }
    function record() {
      const s = tr.m.steps();
      hist.push({ s, t: spreadLoss(tr.m, set.train, NEVAL), v: spreadLoss(tr.m, set.val, NEVAL) });
      if (s % 50 === 0) sample = decode(tr.m.generate(encode('the '), 56, 1, rng(5 + s)));
    }
    function draw() {
      if (!visible(svg)) return;
      const top = S.s.value === 'story' ? 4.2 : 3.4, cx = 46, cw = 500, cy = 10, chh = 168, X = s => cx + cw * s / MAX, Y = v => cy + chh - chh * Math.min(v, top) / top, o = [];
      o.push(`<rect x="${cx}" y="${cy}" width="${cw}" height="${chh}" style="fill:none;stroke:var(--line)"/>`);
      (top > 4 ? [0, 1, 2, 3, 4] : [0, 1, 2, 3]).forEach(v => o.push(`<text class="sm" x="${cx - 5}" y="${Y(v) + 4}" text-anchor="end">${v}</text><line x1="${cx}" x2="${cx + cw}" y1="${Y(v)}" y2="${Y(v)}" style="stroke:var(--line);stroke-dasharray:2 4"/>`));
      [0, 500, 1000, 1500].forEach(v => o.push(`<text class="sm" x="${X(v)}" y="${cy + chh + 14}" text-anchor="middle">${v}</text>`));
      o.push(`<text class="sm" x="${cx + cw - 4}" y="${cy + chh + 30}" text-anchor="end">training step</text><text class="sm" x="12" y="${cy + chh / 2}" text-anchor="middle" transform="rotate(-90 12 ${cy + chh / 2})">loss (nats per character)</text>`);
      const halo = 'paint-order:stroke;stroke:var(--surface);stroke-width:4px;stroke-linejoin:round', labels = [];
      o.push(`<g style="${pal('slate')}"><line class="ps" x1="${cx}" x2="${cx + cw}" y1="${Y(base)}" y2="${Y(base)}" style="stroke-width:1.6;stroke-dasharray:6 4"/></g>`);
      labels.push(`<g style="${pal('slate')}"><text class="pt" x="${cx + cw - 4}" y="${Y(base) - 5}" text-anchor="end" style="${halo}">bigram on new text ${base.toFixed(2)}</text></g>`);
      if (S.s.value === 'lang') {
        o.push(`<g style="${pal('green')}"><line class="ps" x1="${cx}" x2="${cx + cw}" y1="${Y(H)}" y2="${Y(H)}" style="stroke-width:1.6;stroke-dasharray:6 4"/></g>`);
        labels.push(`<g style="${pal('green')}"><text class="pt" x="${cx + cw - 4}" y="${Y(H) - 5}" text-anchor="end" style="${halo}">entropy of the language ${H.toFixed(2)}</text></g>`);
      }
      const line = (k, col) => o.push(`<g style="${pal(col)}"><polyline class="ps" points="${hist.map(h => `${X(h.s).toFixed(1)},${Y(h[k]).toFixed(1)}`).join(' ')}" style="stroke-width:2.4"/></g>`);
      line('v', 'orange'); line('t', 'blue'); o.push(...labels);
      const ly = cy + chh + 30;
      o.push(`<g style="${pal('blue')}"><line class="ps" x1="${cx}" x2="${cx + 18}" y1="${ly - 4}" y2="${ly - 4}" style="stroke-width:2.4"/><text class="pt" x="${cx + 23}" y="${ly}" style="font-weight:700">training text</text></g>`);
      o.push(`<g style="${pal('orange')}"><line class="ps" x1="${cx + 112}" x2="${cx + 130}" y1="${ly - 4}" y2="${ly - 4}" style="stroke-width:2.4"/><text class="pt" x="${cx + 135}" y="${ly}" style="font-weight:700">new text</text></g>`);
      svg.innerHTML = o.join('');
      const h = hist[hist.length - 1];
      $('.m-s').textContent = h.s; $('.m-t').textContent = h.t.toFixed(3); $('.m-v').textContent = h.v.toFixed(3);
      gen.innerHTML = `<i>step ${Math.floor(h.s / 50) * 50}, after "the":</i>${esc(sample.slice(4))}`;
      const story = S.s.value === 'story', cheat = !S.m.checked;
      say.innerHTML = h.s === 0 ? `<b>Untrained.</b> The loss starts near ln ${CHARS.length} = ${Math.log(CHARS.length).toFixed(2)}: every one of the ${CHARS.length} characters is about equally likely, so the writing is noise. Press Train.`
        : cheat && h.t < (story ? 0.1 : H) ? `<b>${story ? 'Copying.' : `Below the entropy, ${H.toFixed(2)}.`}</b> ${story ? 'Losses this low, even on new text, are not honest.' : 'No honest model gets there.'} Without the mask each position reads the very character it must predict, and copies it. Asked to write, it has nothing ahead to copy, so it mostly writes garbage.`
          : story && h.v > base ? `<b>Memorizing.</b> On its ${set.train.length} training characters the loss keeps falling, but on new text it is worse than the bigram: there is too little text to learn more than the text itself.`
            : h.s < 200 ? `<b>Step ${h.s}.</b> First the frequent characters, then spaces and "the", then whole words: the loss falls fastest while the easy patterns are being learned.`
              : `<b>Step ${h.s}.</b> The loss on new sentences follows the training loss, far below the bigram's ${base.toFixed(2)}: the model learned the language, not the text. ${story ? '' : `The gap to ${H.toFixed(2)} is mostly the first characters of each window, which have little context.`}`;
    }
    function stop() { if (raf) { cancelAnimationFrame(raf); raf = 0; } busy = false; $('[data-a=play]').textContent = 'Train'; }
    function work(budget) {
      const t0 = performance.now();
      while (tr.m.steps() < MAX && performance.now() - t0 < budget) { tr.stepOnce(); if (tr.m.steps() % EVERY === 0) record(); }
    }
    function frame() {
      if (!visible(svg)) { stop(); return; }
      work(reduced() ? 40 : 14);
      if (!reduced() || tr.m.steps() >= MAX) draw(); else $('.m-s').textContent = tr.m.steps();
      if (tr.m.steps() >= MAX) stop(); else raf = requestAnimationFrame(frame);
    }
    function play() {
      if (busy) { stop(); return; }
      if (tr.m.steps() >= MAX) { build(); }
      busy = true; $('[data-a=play]').textContent = 'Pause'; raf = requestAnimationFrame(frame);
    }
    $('[data-a=play]').addEventListener('click', play);
    $('[data-a=step]').addEventListener('click', () => { stop(); for (let i = 0; i < 10 && tr.m.steps() < MAX; i++) { tr.stepOnce(); if (tr.m.steps() % EVERY === 0) record(); } if (hist[hist.length - 1].s !== tr.m.steps()) record(); draw(); });
    $('[data-a=reset]').addEventListener('click', () => { stop(); build(); draw(); });
    Object.values(S).forEach(s => s.addEventListener('change', () => { stop(); build(); draw(); }));
    build(); draw();
    return { redraw() { draw(); }, onSlide() { draw(); }, destroy() { stop(); }, _tr: () => tr };
  };

  /* ====================================================================
     c11gptlook: inside the trained model: attention of each head and the next-character probabilities
     ==================================================================== */
  W.c11gptlook = function (el) {
    const n = ++uid, STEPS = 600, PRESETS = ['the fox ', 'the cat sat ', 'the dog looked ', 'the bird ran to the ', 'the cat sat on the mat . the '];
    const LABELS = ['the fox', 'the cat sat', 'the dog looked', '… ran to the', '… mat . the'];
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Inside the tiny GPT')}</b><span class="mini">the model of the simulation (2 heads), trained for ${STEPS} steps on the toy language when you first see it</span></div>
      <div class="bench-b c11-l">
        <div><svg viewBox="0 0 560 262" role="img" aria-labelledby="c11look-d${n}"><desc id="c11look-d${n}">Top: the last characters of the prompt. Middle: for each of the two attention heads, how strongly the last position attends to each earlier character. Bottom: the model's probabilities for the next character.</desc></svg></div>
        <div class="panel">
          <label for="c11look-i${n}" style="font:600 .85em var(--ui)">prompt</label>
          <input type="text" id="c11look-i${n}" value="the cat sat " maxlength="60" spellcheck="false" autocomplete="off">
          <div class="chips">${PRESETS.map((p, i) => `<button class="btn" type="button" data-p="${i}">${esc(LABELS[i])}</button>`).join('')}</div>
          <div class="btns"><button class="btn primary" type="button" data-a="next">Add likeliest</button><button class="btn" type="button" data-a="sample">Add sampled</button></div>
        </div>
      </div>
      <div class="c11-l" style="margin-top:.5em"><div class="say" aria-live="polite"></div></div>`;
    const $ = s => el.querySelector(s), svg = $('svg'), say = $('.say'), inp = $(`#c11look-i${n}`);
    let tr = null, raf = 0, seen = null, u = rng(77);
    function ready() { return tr && tr.m.steps() >= STEPS; }
    function draw() {
      if (!visible(svg)) return;
      const o = [];
      if (!ready()) {
        const k = tr ? tr.m.steps() : 0;
        o.push(`<text class="ink" x="280" y="118" text-anchor="middle" style="font-weight:700">Training the model: step ${k} of ${STEPS}</text>`);
        o.push(`<g style="${pal('blue')}"><rect class="pf" x="130" y="134" width="300" height="12" rx="6"/><rect class="pd" x="130" y="134" width="${(300 * k / STEPS).toFixed(1)}" height="12" rx="6"/></g>`);
        svg.innerHTML = o.join(''); say.innerHTML = '<b>One moment.</b> The same code as the simulation trains a fresh model in your browser.'; return;
      }
      const ids = encode(inp.value).slice(-tr.m.cfg.T);
      if (!ids.length) { svg.innerHTML = ''; say.innerHTML = 'Type a prompt using the letters of the toy language.'; return; }
      const f = tr.m.forward(ids), N = ids.length, last = N - 1, cw = 29.5, x0 = 556 - N * cw;
      o.push(`<text class="sm" x="8" y="26">${N < tr.m.cfg.T ? 'prompt' : 'last 16'}</text>`);
      ids.forEach((c, i) => o.push(`<g style="${pal('slate')}"><rect class="pf" x="${x0 + i * cw + 1}" y="10" width="${cw - 2}" height="24" rx="4" style="stroke-width:1"/></g><text class="mono" x="${x0 + i * cw + cw / 2}" y="27" text-anchor="middle">${esc(show(CHARS[c]))}</text>`));
      const cols = ['blue', 'purple', 'teal', 'orange'];
      f.blocks[0].att.forEach((A, hh) => {
        const y = 46 + hh * 34, col = cols[hh % cols.length];
        o.push(`<g style="${pal(col)}"><text class="pt" x="8" y="${y + 17}" style="font-weight:700">head ${hh + 1}</text></g>`);
        let best = 0; for (let s = 0; s <= last; s++) if (A[last * N + s] > A[last * N + best]) best = s;
        for (let s = 0; s <= last; s++) {
          const a = A[last * N + s];
          o.push(`<g style="${pal(col)}"><rect class="pd" x="${x0 + s * cw + 1}" y="${y}" width="${cw - 2}" height="26" rx="4" style="opacity:${(0.08 + 0.92 * a).toFixed(3)}"/></g>`);
          if (a >= 0.1) o.push(`<text x="${x0 + s * cw + cw / 2}" y="${y + 17}" text-anchor="middle" style="font:600 10px var(--ui);fill:${a > 0.45 ? 'var(--surface)' : 'var(--ink)'}">${Math.round(100 * a)}</text>`);
        }
      });
      const pr = Array.from(tr.m.probsAt(f.logits, last)).map((p, j) => [p, j]).sort((a, b) => b[0] - a[0]).slice(0, 6);
      const yb = 46 + f.blocks[0].att.length * 34 + 16;
      o.push(`<text class="ink" x="8" y="${yb}" style="font-weight:700">next character</text>`);
      pr.forEach(([p, j], i) => {
        const y = yb + 10 + i * 20;
        o.push(`<text class="mono" x="128" y="${y + 13}" text-anchor="end">${esc(show(CHARS[j]))}</text><g style="${pal(i ? 'slate' : 'green')}"><rect class="pd" x="136" y="${y + 2}" width="${Math.max(1, 360 * p).toFixed(1)}" height="14" rx="3"/></g><text class="sm" x="${142 + 360 * p}" y="${y + 13}">${(100 * p).toFixed(1)}%</text>`);
      });
      svg.innerHTML = o.join('');
      const top = pr[0], A0 = f.blocks[0].att;
      const look = A0.map(A => { let b = 0; for (let s = 0; s <= last; s++) if (A[last * N + s] > A[last * N + b]) b = s; return `"${show(CHARS[ids[b]])}" ${last - b === 0 ? '(itself)' : `${last - b} back`}`; });
      say.innerHTML = `<b>Next: "${esc(show(CHARS[top[1]]))}" at ${(100 * top[0]).toFixed(top[0] > 0.995 ? 1 : 0)}%.</b> From the last position, head 1 looks hardest at ${look[0]} and head 2 at ${look[1]}. Numbers are attention weights in percent; each row sums to 100.`;
    }
    function trainChunk() {
      const t0 = performance.now();
      while (tr.m.steps() < STEPS && performance.now() - t0 < 14) tr.stepOnce();
      draw();
      raf = tr.m.steps() < STEPS ? requestAnimationFrame(trainChunk) : 0;
    }
    function start() { if (!tr) tr = Trainer({ H: 2 }, { train: SETS.lang.train, val: SETS.lang.val, seed: 1 }); if (!ready() && !raf) raf = requestAnimationFrame(trainChunk); }
    function add(greedy) {
      if (!ready()) return;
      const ids = encode(inp.value).slice(-tr.m.cfg.T); if (!ids.length) return;
      const f = tr.m.forward(ids), pr = tr.m.probsAt(f.logits, ids.length - 1);
      let j = 0;
      if (greedy) { for (let k = 1; k < pr.length; k++) if (pr[k] > pr[j]) j = k; } else { let r = u(); for (; j < pr.length - 1; j++) { r -= pr[j]; if (r < 0) break; } }
      inp.value = (inp.value + CHARS[j]).slice(-60); draw();
    }
    inp.addEventListener('input', () => { inp.value = Array.from(inp.value.toLowerCase()).filter(c => c in STOI).join(''); draw(); });
    el.querySelectorAll('[data-p]').forEach(b => b.addEventListener('click', () => { inp.value = PRESETS[+b.dataset.p]; draw(); }));
    $('[data-a=next]').addEventListener('click', () => add(true));
    $('[data-a=sample]').addEventListener('click', () => add(false));
    seen = whenSeen(el, start);
    draw();
    return { redraw() { draw(); }, onSlide() { start(); draw(); }, destroy() { if (raf) cancelAnimationFrame(raf); raf = 0; seen && seen.disconnect(); }, _tr: () => tr };
  };
})();
