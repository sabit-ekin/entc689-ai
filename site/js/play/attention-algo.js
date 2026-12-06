/* Attention lab: the algorithms, with no DOM, so tools/check_playgrounds.py can test them in node.
   A tiny transformer written out by hand: token and position embeddings, L pre-norm blocks (multi-head
   self-attention with an optional causal mask, a GELU MLP, layer norms and residual connections), a final layer
   norm and an output layer that classifies every position. Forward and backward passes are explicit; Adam trains it.
   The page (attention.js) draws and explains from the cache that forward() returns, so the numbers it shows are
   the numbers the model computed.

   Toy tasks (every position gets its own answer):
     reverse   y_i = x_{n-1-i}                       bidirectional
     sort      y_i = the i-th smallest of x          bidirectional
     copy      y_i = x_i                             bidirectional
     max       y_i = max(x_0..x_i), the running max  causal
     count     y_i = how many times x_i occurs in x  bidirectional
     induction a pattern of distinct tokens, then the pattern again; predict the next token where it is
               determined by the first copy           causal */
(function (root, factory) {
  const node = typeof module === 'object' && module.exports;
  const A = factory(node ? require('./pgmath.js') : root.PGM);
  if (node) module.exports = A; else (root.PGA = root.PGA || {}).attention = A;
})(typeof self !== 'undefined' ? self : this, function (M) {
  'use strict';
  const { rng } = M;

  /* ---------- tasks ---------- */
  const DIG = n => Array.from({ length: n }, (_, i) => String(i));
  const TASKS = {
    reverse: {
      name: 'Reverse', causal: false, vin: 10, vout: () => 10, inLabels: DIG(10), outLabels: () => DIG(10),
      desc: 'Write the sequence backwards: position i must output the token at position n − 1 − i.',
      gen(r, T) { const x = Array.from({ length: T }, () => r.int(10)); return { x, y: x.slice().reverse() }; },
      target: x => x.slice().reverse()
    },
    sort: {
      name: 'Sort', causal: false, vin: 10, vout: () => 10, inLabels: DIG(10), outLabels: () => DIG(10),
      desc: 'Sort the digits: position i must output the i-th smallest token.',
      gen(r, T) { const x = Array.from({ length: T }, () => r.int(10)); return { x, y: x.slice().sort((a, b) => a - b) }; },
      target: x => x.slice().sort((a, b) => a - b)
    },
    copy: {
      name: 'Copy', causal: false, vin: 10, vout: () => 10, inLabels: DIG(10), outLabels: () => DIG(10),
      desc: 'Copy the input: position i outputs its own token. The easy baseline: no attention is needed.',
      gen(r, T) { const x = Array.from({ length: T }, () => r.int(10)); return { x, y: x.slice() }; },
      target: x => x.slice()
    },
    max: {
      name: 'Running maximum', causal: true, vin: 10, vout: () => 10, inLabels: DIG(10), outLabels: () => DIG(10),
      desc: 'Output the largest token seen so far: y_i = max(x_0, …, x_i). Decoder-style: each position sees only itself and the past.',
      gen(r, T) { const x = Array.from({ length: T }, () => r.int(10)); return { x, y: TASKS.max.target(x) }; },
      target: x => { let m = -1; return x.map(v => (m = Math.max(m, v))); }
    },
    count: {
      name: 'Count occurrences', causal: false, vin: 6, vout: T => T + 1, inLabels: DIG(6), outLabels: T => DIG(T + 1),
      desc: 'Count how many times each token occurs in the whole sequence (tokens 0 to 5, so repeats are common).',
      gen(r, T) { const x = Array.from({ length: T }, () => r.int(6)); return { x, y: TASKS.count.target(x) }; },
      target: x => x.map(v => x.filter(w => w === v).length)
    },
    induction: {
      name: 'Repeat a pattern (fixed length)', causal: true, vin: 10, vout: () => 10, inLabels: DIG(10), outLabels: () => DIG(10),
      desc: 'A pattern of distinct tokens, then the same pattern again. Predict the next token wherever the first copy determines it (the other positions are not scored). Decoder-style.',
      period: T => Math.floor(T / 2),
      gen(r, T) {
        const P = Math.floor(T / 2), pool = r.shuffle(DIG(10).map(Number)), pat = pool.slice(0, P), x = [];
        for (let i = 0; i < T; i++) x.push(pat[i % P]);
        return { x, y: TASKS.induction.target(x) };
      },
      target: x => { const T = x.length, P = Math.floor(T / 2); return x.map((_, i) => (i >= P - 1 && i < T - 1 ? x[i + 1] : -1)); }
    }
  };
  const TASK_ORDER = ['reverse', 'sort', 'copy', 'max', 'count', 'induction'];
  function makeSet(task, T, n, r) {
    const tk = TASKS[task], out = [];
    for (let k = 0; k < n; k++) out.push(tk.gen(r, T));
    return out;
  }

  /* ---------- small dense helpers on Float64Array (row-major) ---------- */
  // C[n x q] = A[n x p] B[p x q] (+ bias)
  function mm(A, B, n, p, q, bias) {
    const C = new Float64Array(n * q);
    for (let i = 0; i < n; i++) {
      const ci = i * q;
      if (bias) for (let j = 0; j < q; j++) C[ci + j] = bias[j];
      for (let k = 0; k < p; k++) { const a = A[i * p + k]; if (a === 0) continue; const bk = k * q; for (let j = 0; j < q; j++) C[ci + j] += a * B[bk + j]; }
    }
    return C;
  }
  // backward of C = A B (+ bias): returns dA = dC Bᵀ; adds Aᵀ dC to dB and the column sums of dC to dbias
  function mmBack(dC, A, B, n, p, q, dB, dbias) {
    const dA = new Float64Array(n * p);
    for (let i = 0; i < n; i++) {
      const ci = i * q;
      for (let k = 0; k < p; k++) {
        const bk = k * q, a = A[i * p + k]; let s = 0;
        for (let j = 0; j < q; j++) { const g = dC[ci + j]; s += g * B[bk + j]; dB[bk + j] += a * g; }
        dA[i * p + k] = s;
      }
      if (dbias) for (let j = 0; j < q; j++) dbias[j] += dC[ci + j];
    }
    return dA;
  }
  const LN_EPS = 1e-5;
  // layer norm of each row: y = g ⊙ (x − mean) / sqrt(var + ε) + b (var with divisor d)
  function lnFwd(X, n, d, g, b) {
    const Y = new Float64Array(n * d), XH = new Float64Array(n * d), R = new Float64Array(n), MU = new Float64Array(n), VAR = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      let m = 0; for (let j = 0; j < d; j++) m += X[i * d + j]; m /= d;
      let v = 0; for (let j = 0; j < d; j++) { const e = X[i * d + j] - m; v += e * e; } v /= d;
      const r = 1 / Math.sqrt(v + LN_EPS); R[i] = r; MU[i] = m; VAR[i] = v;
      for (let j = 0; j < d; j++) { const xh = (X[i * d + j] - m) * r; XH[i * d + j] = xh; Y[i * d + j] = xh * g[j] + b[j]; }
    }
    return { Y, XH, R, MU, VAR };
  }
  function lnBack(dY, c, n, d, g, dg, db) {
    const dX = new Float64Array(n * d);
    for (let i = 0; i < n; i++) {
      let s1 = 0, s2 = 0;
      for (let j = 0; j < d; j++) { const dy = dY[i * d + j], xh = c.XH[i * d + j]; dg[j] += dy * xh; db[j] += dy; const dxh = dy * g[j]; s1 += dxh; s2 += dxh * xh; }
      s1 /= d; s2 /= d;
      for (let j = 0; j < d; j++) dX[i * d + j] = c.R[i] * (dY[i * d + j] * g[j] - s1 - c.XH[i * d + j] * s2);
    }
    return dX;
  }
  const GC = Math.sqrt(2 / Math.PI);
  const gelu = z => 0.5 * z * (1 + Math.tanh(GC * (z + 0.044715 * z * z * z)));
  const geluGrad = z => { const th = Math.tanh(GC * (z + 0.044715 * z * z * z)); return 0.5 * (1 + th) + 0.5 * z * (1 - th * th) * GC * (1 + 3 * 0.044715 * z * z); };
  const entropy = p => { let h = 0; for (const v of p) if (v > 0) h -= v * Math.log(v); return h; };
  function softmaxRow(s) { let m = -Infinity; for (const v of s) if (v > m) m = v; const e = s.map(v => (v === -Infinity ? 0 : Math.exp(v - m))); const z = e.reduce((a, b) => a + b, 0); return e.map(v => v / z); }

  // the sinusoidal position table of "Attention is all you need": PE[i, 2k] = sin(i / 10000^(2k/d)), PE[i, 2k+1] = cos(…)
  function sinusoid(T, d) {
    const P = new Float64Array(T * d);
    for (let i = 0; i < T; i++) for (let k = 0; k < d; k += 2) { const w = Math.pow(10000, -k / d); P[i * d + k] = Math.sin(i * w); if (k + 1 < d) P[i * d + k + 1] = Math.cos(i * w); }
    return P;
  }

  /* ---------- the model ---------- */
  // cfg: task, T (sequence length), d (width), H (heads), L (blocks), mlp (MLP width = mlp × d), pos ('learned' | 'sin' | 'none'), causal
  function createModel(cfg, seed) {
    const c = Object.assign({ task: 'reverse', T: 6, d: 32, H: 2, L: 1, mlp: 2, pos: 'learned' }, cfg);
    const tk = TASKS[c.task];
    if (c.causal == null) c.causal = tk.causal;
    c.vin = tk.vin; c.vout = tk.vout(c.T); c.F = c.mlp * c.d; c.dk = c.d / c.H;
    const { d, F, T, L, vin, vout } = c, u = rng(seed == null ? 1 : seed), P = [], by = {};
    function add(name, group, shape, init) {
      const n = shape.reduce((a, b) => a * b, 1), w = new Float64Array(n);
      for (let i = 0; i < n; i++) w[i] = init === 'one' ? 1 : init === 'zero' ? 0 : init * u.normal();
      const p = { name, group, shape, w, g: new Float64Array(n), m: new Float64Array(n), v: new Float64Array(n) };
      P.push(p); by[name] = p; return p;
    }
    add('tok', 'embeddings', [vin, d], 1);
    if (c.pos === 'learned') add('pos', 'embeddings', [T, d], 1);
    const sinT = c.pos === 'sin' ? sinusoid(T, d) : null;
    for (let l = 0; l < L; l++) {
      add(`L${l}.ln1.g`, 'layer norm gains', [d], 'one'); add(`L${l}.ln1.b`, 'layer norm biases', [d], 'zero');
      add(`L${l}.Wq`, 'Wq', [d, d], 1 / Math.sqrt(d)); add(`L${l}.Wk`, 'Wk', [d, d], 1 / Math.sqrt(d)); add(`L${l}.Wv`, 'Wv', [d, d], 1 / Math.sqrt(d));
      add(`L${l}.Wo`, 'Wo', [d, d], 1 / Math.sqrt(d * 2 * L)); add(`L${l}.bo`, 'Wo', [d], 'zero');
      add(`L${l}.ln2.g`, 'layer norm gains', [d], 'one'); add(`L${l}.ln2.b`, 'layer norm biases', [d], 'zero');
      add(`L${l}.W1`, 'MLP', [d, F], 1 / Math.sqrt(d)); add(`L${l}.b1`, 'MLP', [F], 'zero');
      add(`L${l}.W2`, 'MLP', [F, d], 1 / Math.sqrt(F * 2 * L)); add(`L${l}.b2`, 'MLP', [d], 'zero');
    }
    add('lnf.g', 'layer norm gains', [d], 'one'); add('lnf.b', 'layer norm biases', [d], 'zero');
    add('Wout', 'output', [d, vout], 1 / Math.sqrt(d)); add('bout', 'output', [vout], 'zero');
    let steps = 0;

    // the position vectors added to the token embeddings (row i), whatever the encoding
    function posRow(i) { if (c.pos === 'learned') return by.pos.w.subarray(i * d, (i + 1) * d); if (sinT) return sinT.subarray(i * d, (i + 1) * d); return new Float64Array(d); }

    /* forward pass of one sequence x (length n ≤ T). o.noScale: scores not divided by √d_k (inference only);
       o.temp: every score also divided by this temperature τ (inference only, default 1); o.causal: override the mask.
       Returns everything the page shows and the backward pass needs. */
    function forward(x, o) {
      o = o || {};
      const temp = o.temp > 0 ? o.temp : 1;
      const n = x.length, H = c.H, dk = c.dk, scale = (o.noScale ? 1 : 1 / Math.sqrt(dk)) / temp, causal = o.causal == null ? c.causal : o.causal;
      const X0 = new Float64Array(n * d), E = new Float64Array(n * d), PE = new Float64Array(n * d);
      for (let i = 0; i < n; i++) { const pr = posRow(i); for (let j = 0; j < d; j++) { E[i * d + j] = by.tok.w[x[i] * d + j]; PE[i * d + j] = pr[j]; X0[i * d + j] = E[i * d + j] + PE[i * d + j]; } }
      let X = X0; const layers = [];
      for (let l = 0; l < L; l++) {
        const g = nm => by[`L${l}.${nm}`].w;
        const ln1 = lnFwd(X, n, d, g('ln1.g'), g('ln1.b'));
        const Q = mm(ln1.Y, g('Wq'), n, d, d), K = mm(ln1.Y, g('Wk'), n, d, d), V = mm(ln1.Y, g('Wv'), n, d, d);
        const S = [], att = [], Ocat = new Float64Array(n * d);
        for (let h = 0; h < H; h++) {
          const off = h * dk, Sh = new Float64Array(n * n), Ah = new Float64Array(n * n);
          for (let i = 0; i < n; i++) {
            let mx = -Infinity;
            for (let j = 0; j < n; j++) {
              if (causal && j > i) { Sh[i * n + j] = -Infinity; continue; }
              let s = 0; for (let k = 0; k < dk; k++) s += Q[i * d + off + k] * K[j * d + off + k];
              s *= scale; Sh[i * n + j] = s; if (s > mx) mx = s;
            }
            let z = 0; for (let j = 0; j < n; j++) { const e = Sh[i * n + j] === -Infinity ? 0 : Math.exp(Sh[i * n + j] - mx); Ah[i * n + j] = e; z += e; }
            for (let j = 0; j < n; j++) Ah[i * n + j] /= z;
            for (let j = 0; j < n; j++) { const a = Ah[i * n + j]; if (a === 0) continue; for (let k = 0; k < dk; k++) Ocat[i * d + off + k] += a * V[j * d + off + k]; }
          }
          S.push(Sh); att.push(Ah);
        }
        const attOut = mm(Ocat, g('Wo'), n, d, d, g('bo'));
        const X1 = new Float64Array(n * d); for (let k = 0; k < n * d; k++) X1[k] = X[k] + attOut[k];
        const ln2 = lnFwd(X1, n, d, g('ln2.g'), g('ln2.b'));
        const Hpre = mm(ln2.Y, g('W1'), n, d, F, g('b1')), Hact = Hpre.map(gelu);
        const Mo = mm(Hact, g('W2'), n, F, d, g('b2'));
        const X2 = new Float64Array(n * d); for (let k = 0; k < n * d; k++) X2[k] = X1[k] + Mo[k];
        layers.push({ Xin: X, ln1, Q, K, V, S, att, Ocat, attOut, X1, ln2, Hpre, Hact, mlpOut: Mo, X2 });
        X = X2;
      }
      const lnf = lnFwd(X, n, d, by['lnf.g'].w, by['lnf.b'].w);
      const logits = mm(lnf.Y, by.Wout.w, n, d, vout, by.bout.w);
      const probs = [];
      for (let i = 0; i < n; i++) probs.push(softmaxRow(Array.from(logits.subarray(i * vout, (i + 1) * vout))));
      return { x, n, d, H, dk, vout, scale, temp, causal, noScale: !!o.noScale, E, PE, X0, layers, Xf: X, lnf, logits, probs };
    }

    // cross-entropy summed over the scored positions (y_i ≥ 0) of one sequence; adds the gradients × w to p.g
    function backward(f, y, w) {
      const n = f.n, H = c.H, dk = c.dk, scale = f.scale;
      let loss = 0;
      const dlog = new Float64Array(n * vout);
      for (let i = 0; i < n; i++) {
        if (y[i] < 0) continue;
        const p = f.probs[i]; loss -= Math.log(Math.max(p[y[i]], 1e-300));
        for (let k = 0; k < vout; k++) dlog[i * vout + k] = w * (p[k] - (k === y[i] ? 1 : 0));
      }
      const dZ = mmBack(dlog, f.lnf.Y, by.Wout.w, n, d, vout, by.Wout.g, by.bout.g);
      let dX = lnBack(dZ, f.lnf, n, d, by['lnf.g'].w, by['lnf.g'].g, by['lnf.b'].g);
      for (let l = L - 1; l >= 0; l--) {
        const C = f.layers[l], P_ = nm => by[`L${l}.${nm}`];
        // X2 = X1 + MLP(LN2(X1))
        const dH = mmBack(dX, C.Hact, P_('W2').w, n, F, d, P_('W2').g, P_('b2').g);
        for (let k = 0; k < n * F; k++) dH[k] *= geluGrad(C.Hpre[k]);
        const dB = mmBack(dH, C.ln2.Y, P_('W1').w, n, d, F, P_('W1').g, P_('b1').g);
        const dX1 = lnBack(dB, C.ln2, n, d, P_('ln2.g').w, P_('ln2.g').g, P_('ln2.b').g);
        for (let k = 0; k < n * d; k++) dX1[k] += dX[k];
        // X1 = X + Attn(LN1(X))
        const dO = mmBack(dX1, C.Ocat, P_('Wo').w, n, d, d, P_('Wo').g, P_('bo').g);
        const dQ = new Float64Array(n * d), dK = new Float64Array(n * d), dV = new Float64Array(n * d);
        for (let h = 0; h < H; h++) {
          const off = h * dk, Ah = C.att[h], dA = new Float64Array(n);
          for (let i = 0; i < n; i++) {
            let sum = 0;
            for (let j = 0; j < n; j++) {
              const a = Ah[i * n + j]; if (a === 0) { dA[j] = 0; continue; }
              let s = 0; for (let k = 0; k < dk; k++) { s += dO[i * d + off + k] * C.V[j * d + off + k]; dV[j * d + off + k] += a * dO[i * d + off + k]; }
              dA[j] = s; sum += a * s;
            }
            for (let j = 0; j < n; j++) {
              const a = Ah[i * n + j]; if (a === 0) continue;
              const ds = a * (dA[j] - sum) * scale;
              for (let k = 0; k < dk; k++) { dQ[i * d + off + k] += ds * C.K[j * d + off + k]; dK[j * d + off + k] += ds * C.Q[i * d + off + k]; }
            }
          }
        }
        const dA1 = mmBack(dQ, C.ln1.Y, P_('Wq').w, n, d, d, P_('Wq').g);
        const dA2 = mmBack(dK, C.ln1.Y, P_('Wk').w, n, d, d, P_('Wk').g);
        const dA3 = mmBack(dV, C.ln1.Y, P_('Wv').w, n, d, d, P_('Wv').g);
        for (let k = 0; k < n * d; k++) dA1[k] += dA2[k] + dA3[k];
        const dXin = lnBack(dA1, C.ln1, n, d, P_('ln1.g').w, P_('ln1.g').g, P_('ln1.b').g);
        for (let k = 0; k < n * d; k++) dXin[k] += dX1[k];
        dX = dXin;
      }
      // X0 = tok[x] + pos
      for (let i = 0; i < n; i++) {
        const t = f.x[i];
        for (let j = 0; j < d; j++) { by.tok.g[t * d + j] += dX[i * d + j]; if (c.pos === 'learned') by.pos.g[i * d + j] += dX[i * d + j]; }
      }
      return loss;
    }
    const zeroGrad = () => P.forEach(p => p.g.fill(0));
    const scored = batch => batch.reduce((s, b) => s + b.y.filter(v => v >= 0).length, 0);
    // the mean cross-entropy over every scored position of the batch, and its gradient in p.g
    function lossAndGrad(batch) {
      zeroGrad();
      const N = Math.max(1, scored(batch)); let loss = 0;
      for (const b of batch) loss += backward(forward(b.x), b.y, 1 / N);
      return loss / N;
    }
    function loss(batch) {
      const N = Math.max(1, scored(batch)); let s = 0;
      for (const b of batch) { const f = forward(b.x); b.y.forEach((t, i) => { if (t >= 0) s -= Math.log(Math.max(f.probs[i][t], 1e-300)); }); }
      return s / N;
    }
    // one Adam step (with the gradient clipped to norm `clip`)
    function trainStep(batch, o) {
      o = o || {};
      const lr = o.lr || 3e-3, b1 = 0.9, b2 = 0.999, eps = 1e-8, clip = o.clip == null ? 1 : o.clip;
      const L_ = lossAndGrad(batch);
      let gn = 0; for (const p of P) for (let k = 0; k < p.g.length; k++) gn += p.g[k] * p.g[k];
      gn = Math.sqrt(gn); const cs = clip && gn > clip ? clip / gn : 1;
      steps++;
      const bc1 = 1 - Math.pow(b1, steps), bc2 = 1 - Math.pow(b2, steps);
      for (const p of P) for (let k = 0; k < p.w.length; k++) {
        const g = p.g[k] * cs;
        p.m[k] = b1 * p.m[k] + (1 - b1) * g; p.v[k] = b2 * p.v[k] + (1 - b2) * g * g;
        p.w[k] -= lr * (p.m[k] / bc1) / (Math.sqrt(p.v[k] / bc2) + eps);
      }
      return { loss: L_, gradNorm: gn };
    }
    // loss, per-token accuracy and whole-sequence accuracy on a fixed set
    function evaluate(set, o) {
      let s = 0, N = 0, ok = 0, seqOk = 0;
      for (const b of set) {
        const f = forward(b.x, o); let all = true;
        b.y.forEach((t, i) => { if (t < 0) return; N++; s -= Math.log(Math.max(f.probs[i][t], 1e-300)); if (M.argmax(f.probs[i]) === t) ok++; else all = false; });
        if (all) seqOk++;
      }
      return { loss: s / Math.max(1, N), acc: ok / Math.max(1, N), seqAcc: seqOk / Math.max(1, set.length) };
    }
    function exportWeights() { const o = {}; P.forEach(p => (o[p.name] = { shape: p.shape, data: Array.from(p.w) })); if (sinT) o.sin = { shape: [T, d], data: Array.from(sinT) }; return o; }
    return { cfg: c, P, by, forward, backward, lossAndGrad, loss, trainStep, evaluate, exportWeights, posRow, steps: () => steps, nParams: () => P.reduce((s, p) => s + p.w.length, 0) };
  }

  /* ---------- the numbers behind one attention cell and one token (read from a forward cache) ---------- */
  const row = (A, i, w) => Array.from(A.subarray(i * w, (i + 1) * w));
  const sliceRow = (A, i, d, off, len) => Array.from(A.subarray(i * d + off, i * d + off + len));
  // cell (i, j) of head h in block l: query i looks at key j
  function explainCell(f, l, h, i, j) {
    const C = f.layers[l], n = f.n, d = f.d, dk = f.dk, off = h * dk;
    const q = sliceRow(C.Q, i, d, off, dk), k = sliceRow(C.K, j, d, off, dk), v = sliceRow(C.V, j, d, off, dk);
    const masked = f.causal && j > i;
    let dot = 0; for (let t = 0; t < dk; t++) dot += q[t] * k[t];
    const scores = row(C.S[h], i, n), alphas = row(C.att[h], i, n), alpha = alphas[j];
    const values = []; for (let t = 0; t < n; t++) values.push(sliceRow(C.V, t, d, off, dk));
    const out = sliceRow(C.Ocat, i, d, off, dk);
    return { l, h, i, j, dk, q, k, v, dot, scale: f.scale, scaled: masked ? -Infinity : dot * f.scale, masked, scores, alphas, alpha,
      contrib: v.map(t => alpha * t), out, entropy: entropy(alphas), maxEntropy: Math.log(f.causal ? i + 1 : n), values };
  }
  /* one query row of one head, every key at once (the explain modes of the page):
     q_i, then for every key j: k_j, v_j, the raw dot product q·k_j, the score (scaled, −∞ when masked), the weight α_j,
     the weighted value α_j v_j and its part of the output length, part_j = (α_j v_j)·o/‖o‖, so Σ_j part_j = ‖o‖ exactly.
     Also the checks Σ α_j = 1 and max |Σ α_j v_j − o| (o read from the forward cache), the keys with the largest weight
     (tops: every key within 1e-9 of the maximum, so exact ties all count), and the multi-head step after the head:
     every head's output at i, their concatenation, the W_O projection and the residual add. */
  function explainQuery(f, l, h, i) {
    const C = f.layers[l], n = f.n, d = f.d, dk = f.dk, off = h * dk;
    const q = sliceRow(C.Q, i, d, off, dk), out = sliceRow(C.Ocat, i, d, off, dk);
    const nrm = v => Math.sqrt(v.reduce((s, t) => s + t * t, 0));
    const oNorm = nrm(out), u = out.map(t => (oNorm > 0 ? t / oNorm : 0));
    const sum = new Array(dk).fill(0), keys = [];
    let alphaSum = 0, partsSum = 0;
    for (let j = 0; j < n; j++) {
      const k = sliceRow(C.K, j, d, off, dk), v = sliceRow(C.V, j, d, off, dk), masked = f.causal && j > i;
      let dot = 0; for (let t = 0; t < dk; t++) dot += q[t] * k[t];
      const alpha = C.att[h][i * n + j], contrib = v.map(t => alpha * t);
      let part = 0; for (let t = 0; t < dk; t++) { part += contrib[t] * u[t]; sum[t] += contrib[t]; }
      alphaSum += alpha; partsSum += part;
      keys.push({ j, token: f.x[j], k, v, dot, scaled: masked ? -Infinity : dot * f.scale, score: C.S[h][i * n + j], masked, alpha, contrib, part, kNorm: nrm(k), vNorm: nrm(v), cNorm: nrm(contrib) });
    }
    let amax = -Infinity; keys.forEach(k => { if (k.alpha > amax) amax = k.alpha; });
    const tops = keys.filter(k => !k.masked && k.alpha >= amax - 1e-9).map(k => k.j);
    const maxDiff = Math.max(...sum.map((t, k) => Math.abs(t - out[k])));
    const heads = Array.from({ length: f.H }, (_, hh) => sliceRow(C.Ocat, i, d, hh * dk, dk));
    return { l, h, i, n, dk, scale: f.scale, temp: f.temp, causal: f.causal, token: f.x[i], q, qNorm: nrm(q), keys, out, oNorm, sum, alphaSum, partsSum, maxDiff,
      top: tops[0], tops, amax, entropy: entropy(keys.map(k => k.alpha)), allowed: f.causal ? i + 1 : n,
      xin: row(C.Xin, i, d), xln: row(C.ln1.Y, i, d), heads, concat: row(C.Ocat, i, d), attOut: row(C.attOut, i, d), after: row(C.X1, i, d) };
  }
  // two attention rows over the same keys: total variation distance ½ Σ|a − b|, both entropies and both largest keys
  function compareRows(a, b) {
    let tv = 0; for (let j = 0; j < a.length; j++) tv += Math.abs(a[j] - b[j]);
    const top = r => { let k = 0; for (let j = 1; j < r.length; j++) if (r[j] > r[k]) k = j; return k; };
    return { tv: tv / 2, entA: entropy(a), entB: entropy(b), topA: top(a), topB: top(b) };
  }
  // one query row (from explainQuery): the spread of its scores (largest − smallest, masked keys left out)
  // and the total weight on the keys after the query (0 under a causal mask)
  function rowStats(e) {
    const s = e.keys.filter(k => !k.masked).map(k => k.score);
    return { span: s.length ? Math.max(...s) - Math.min(...s) : 0, later: e.keys.filter(k => k.j > e.i).reduce((t, k) => t + k.alpha, 0) };
  }
  // two forward passes of the same input: the prediction (argmax) at every position, how many differ,
  // and how many each gets right among the scored positions (target ≥ 0)
  function comparePredictions(fA, fB, target) {
    const am = p => { let k = 0; for (let c = 1; c < p.length; c++) if (p[c] > p[k]) k = c; return k; };
    const pA = fA.probs.map(am), pB = fB.probs.map(am);
    let changed = 0, rightA = 0, rightB = 0, scored = 0;
    pA.forEach((v, i) => { if (v !== pB[i]) changed++; if (target[i] >= 0) { scored++; if (v === target[i]) rightA++; if (pB[i] === target[i]) rightB++; } });
    return { pA, pB, changed, rightA, rightB, scored };
  }
  // token i: its embedding and position vector, then the residual stream after every attention and MLP sublayer
  function explainToken(f, i) {
    const d = f.d, dk = f.dk;
    const blocks = f.layers.map(C => ({
      ln1: { mu: C.ln1.MU[i], v: C.ln1.VAR[i], xin: row(C.Xin, i, d), xhat: row(C.ln1.XH, i, d), y: row(C.ln1.Y, i, d) },
      heads: Array.from({ length: f.H }, (_, h) => sliceRow(C.Ocat, i, d, h * dk, dk)),
      concat: row(C.Ocat, i, d), attOut: row(C.attOut, i, d), afterAtt: row(C.X1, i, d), mlpOut: row(C.mlpOut, i, d), afterMlp: row(C.X2, i, d)
    }));
    return { i, token: f.x[i], emb: row(f.E, i, d), pos: row(f.PE, i, d), x0: row(f.X0, i, d), blocks, final: row(f.lnf.Y, i, d),
      logits: row(f.logits, i, f.vout), probs: f.probs[i].slice() };
  }

  /* ---------- what each head learned ---------- */
  // average attention mass on simple position patterns, and on the "source": the keys holding the token the answer copies
  function headPatterns(model, set, o) {
    const c = model.cfg, out = [];
    for (let l = 0; l < c.L; l++) {
      const row = [];
      for (let h = 0; h < c.H; h++) row.push({ l, h, self: 0, mirror: 0, prev: 0, first: 0, back: 0, same: 0, source: 0, srcN: 0, entropy: 0, maxEnt: 0, mean: null, n: 0 });
      out.push(row);
    }
    const P = c.task === 'induction' ? TASKS.induction.period(c.T) : 0;
    for (const b of set) {
      const f = model.forward(b.x, o), n = f.n;
      for (let l = 0; l < c.L; l++) for (let h = 0; h < c.H; h++) {
        const r = out[l][h], A = f.layers[l].att[h];
        if (!r.mean) r.mean = new Float64Array(n * n);
        for (let i = 0; i < n; i++) {
          const a = A.subarray(i * n, (i + 1) * n), allowed = f.causal ? i + 1 : n;
          for (let j = 0; j < n; j++) r.mean[i * n + j] += a[j] / set.length;
          if (b.y[i] < 0) continue;   // the scores use the scored positions only
          r.n++;
          r.self += a[i]; r.mirror += a[n - 1 - i]; r.prev += i > 0 ? a[i - 1] : a[0]; r.first += a[0];
          if (P) r.back += i - P + 1 >= 0 ? a[i - P + 1] : 0;
          r.entropy += entropy(Array.from(a)); r.maxEnt += Math.log(allowed);
          { let m = 0; for (let j = 0; j < n; j++) if (b.x[j] === b.x[i] && (!f.causal || j <= i)) m += a[j]; r.same += m; }
          const t = b.y[i];
          if (t >= 0 && c.task !== 'count') { let m = 0; for (let j = 0; j < n; j++) if (b.x[j] === t && (!f.causal || j <= i)) m += a[j]; r.source += m; r.srcN++; }
        }
      }
    }
    for (const row of out) for (const r of row) {
      for (const k of ['self', 'mirror', 'prev', 'first', 'back', 'same', 'entropy', 'maxEnt']) r[k] /= Math.max(1, r.n);
      r.source = r.srcN ? r.source / r.srcN : 0;
      r.uniformity = r.maxEnt > 0 ? r.entropy / r.maxEnt : 0;
      // the best-matching description
      const cand = [['mirror', r.mirror, 'attends to the mirrored position n − 1 − i (the anti-diagonal)'], ['self', r.self, 'attends to its own position (the diagonal)'], ['prev', r.prev, 'attends to the previous position'], ['first', r.first, 'attends to the first position']];
      if (P) cand.push(['back', r.back, `attends ${P - 1} positions back, to the token after the earlier copy (an induction-style lookup; with a fixed pattern length a lookup by position also works)`]);
      // content patterns count only when they beat every position pattern clearly (the mirrored position always holds the answer in reverse)
      const posBest = Math.max(...cand.map(t => t[1]));
      if (r.srcN && c.task !== 'copy' && r.source > posBest + 0.1) cand.push(['source', r.source, 'attends to wherever the answer token sits (a content lookup)']);
      if (r.same > posBest + 0.1 && r.same > r.self + 0.1) cand.push(['same', r.same, 'attends to the positions holding the same token as the query']);
      cand.sort((a, b) => b[1] - a[1]);
      r.best = cand[0][0]; r.bestScore = cand[0][1];
      r.label = r.uniformity > 0.85 ? 'spreads its attention almost evenly (an average over the sequence)' : r.bestScore >= 0.45 ? cand[0][2] : 'a mixed pattern that depends on the tokens';
      r.mean = Array.from(r.mean || []);
    }
    return out;
  }

  /* ---------- a training run: model + infinite fresh data + a fixed evaluation set + history ---------- */
  function Trainer(cfg, o) {
    o = o || {};
    const m = createModel(cfg, o.seed == null ? 1 : o.seed), T = m.cfg.T, task = m.cfg.task;
    const dataR = rng((o.seed || 1) * 7919 + 13), evalSet = makeSet(task, T, o.nEval || 160, rng(424242 + T));
    const hist = [];
    const tr = {
      m, evalSet, hist, batch: o.batch || 32, lr: o.lr || 3e-3,
      record() { const e = m.evaluate(evalSet); hist.push({ s: m.steps(), loss: e.loss, acc: e.acc, seqAcc: e.seqAcc, train: tr.lastLoss }); return e; },
      step() { const r = m.trainStep(makeSet(task, T, tr.batch, dataR), { lr: tr.lr }); tr.lastLoss = r.loss; tr.gradNorm = r.gradNorm; return r; },
      lastLoss: NaN, gradNorm: NaN
    };
    tr.record();
    return tr;
  }

  return { TASKS, TASK_ORDER, makeSet, explainCell, explainQuery, compareRows, rowStats, comparePredictions, explainToken, createModel, Trainer, headPatterns, sinusoid, lnFwd, softmaxRow, entropy, gelu, LN_EPS };
});
