/* Inside a GPT: the algorithms, with no DOM, so tools/check_playgrounds.py can test them in node.
   A small pretrained GPT (generative pre-trained transformer) written out by hand:
     - a character-level byte-pair encoding (BPE) tokenizer, the same rules as tools/play_train/train_gpt.py
     - token + learned position embeddings, pre-layer-norm blocks (causal multi-head attention, then a GELU
       multilayer perceptron, each added to the residual stream), a final layer norm and a tied output head
     - temperature, top-k and top-p (nucleus) sampling with a seeded random number generator
   forward() returns every intermediate so the page (gpt.js) draws and explains the numbers the model computed.
   The weights come from gpt-weights.js (int8 matrices with one float32 scale per row, dequantized here in
   double precision). In node: A.load(require('./gpt-weights.js')). */
(function (root, factory) {
  const node = typeof module === 'object' && module.exports;
  const A = factory(node ? require('./pgmath.js') : root.PGM);
  if (node) module.exports = A; else (root.PGA = root.PGA || {}).gpt = A;
})(typeof self !== 'undefined' ? self : this, function (M) {
  'use strict';
  const LN_EPS = 1e-5, GC = Math.sqrt(2 / Math.PI);

  /* ---------- base64 → bytes (browser atob or node Buffer) ---------- */
  function b64(s) {
    if (typeof Buffer !== 'undefined' && typeof atob !== 'function') { const b = Buffer.from(s, 'base64'); return new Uint8Array(b.buffer, b.byteOffset, b.length); }
    const bin = atob(s), out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }

  /* ---------- tokenizer ---------- */
  // character classes for pre-tokenization: S space, L ASCII letter, D digit, O anything else
  const cclass = c => (c === ' ' ? 'S' : (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ? 'L' : c >= '0' && c <= '9' ? 'D' : 'O');

  function Tokenizer(T) {
    const base = T.base, nb = base.length, merges = T.merges.map(m => [m[0], m[1]]), REP = T.replace || {};
    const strs = ['\ufffd'].concat(Array.from(base));
    const parent = [null].concat(Array.from(base, () => null));
    const rank = new Map();
    merges.forEach((m, r) => { rank.set(m[0] * 65536 + m[1], r); strs.push(strs[m[0]] + strs[m[1]]); parent.push(m); });
    const charId = c => { const o = c.codePointAt(0); return o >= 32 && o <= 126 ? o - 31 : 0; };
    // typographic characters to ASCII, whitespace runs to one space (iterates by code point, as Python does)
    function normalize(s) {
      let o = '';
      for (const c of String(s)) o += Object.prototype.hasOwnProperty.call(REP, c) ? REP[c] : c;
      return o.replace(/[ \t\r\n\f\v]+/g, ' ');
    }
    // split into chunks: letter runs, single digits, single other characters, each with at most one leading space
    function chunks(s) {
      const c = Array.from(s), n = c.length, out = [];
      let i = 0;
      while (i < n) {
        let start;
        if (c[i] === ' ') {
          let j = i; while (j < n && c[j] === ' ') j++;
          if (j < n) { if (j - 1 > i) out.push(c.slice(i, j - 1).join('')); i = j - 1; start = i; i++; }
          else { out.push(c.slice(i, j).join('')); i = j; continue; }
        } else start = i;
        if (cclass(c[i]) === 'L') { while (i < n && cclass(c[i]) === 'L') i++; } else i++;
        out.push(c.slice(start, i).join(''));
      }
      return out;
    }
    // BPE on one chunk: repeatedly merge the lowest-rank adjacent pair (leftmost first). With trace, keep each state.
    function encodeChunk(w, trace) {
      let s = Array.from(w, charId);
      const steps = trace ? [{ ids: s.slice(), rank: -1 }] : null;
      while (s.length > 1) {
        let best = -1;
        for (let i = 0; i < s.length - 1; i++) { const r = rank.get(s[i] * 65536 + s[i + 1]); if (r !== undefined && (best < 0 || r < best)) best = r; }
        if (best < 0) break;
        const [a, b] = merges[best], nid = 1 + nb + best, out = [];
        for (let i = 0; i < s.length;) { if (i < s.length - 1 && s[i] === a && s[i + 1] === b) { out.push(nid); i += 2; } else { out.push(s[i]); i++; } }
        s = out;
        if (trace) steps.push({ ids: s.slice(), rank: best });
      }
      return trace ? { ids: s, steps } : s;
    }
    const cache = new Map();
    function encode(text) {
      const ids = [];
      for (const w of chunks(normalize(text))) {
        let e = cache.get(w);
        if (!e) { e = encodeChunk(w); if (cache.size < 20000) cache.set(w, e); }
        for (const t of e) ids.push(t);
      }
      return ids;
    }
    // every token with the chunk it came from and its position in that chunk
    function encodeDetailed(text) {
      const out = [];
      chunks(normalize(text)).forEach((w, ci) => encodeChunk(w).forEach((id, k) => out.push({ id, str: strs[id], chunk: w, ci, k })));
      return out;
    }
    const decode = ids => ids.map(i => strs[i] === undefined ? '' : strs[i]).join('');
    // how a token was built: a binary tree of merges down to base characters
    function tree(id) { const p = parent[id]; return p ? { id, str: strs[id], rank: id - 1 - nb, left: tree(p[0]), right: tree(p[1]) } : { id, str: strs[id], rank: -1 }; }
    return { normalize, chunks, encode, encodeDetailed, encodeChunk, decode, tree, strs, merges, nBase: nb, size: strs.length, isUnk: id => id === 0, rankOf: id => (id > nb ? id - 1 - nb : -1) };
  }

  /* ---------- weights ---------- */
  function load(W) {
    const qb = b64(W.q8), fb = b64(W.f32), q = new Int8Array(qb.buffer, qb.byteOffset, qb.length), fv = new DataView(fb.buffer, fb.byteOffset, fb.length);
    const f32 = k => fv.getFloat32(4 * k, true);
    const T = {};
    let nParams = 0;
    for (const t of W.tensors) {
      if (t.shape.length === 2) {
        const [r, c] = t.shape, a = new Float64Array(r * c);
        for (let i = 0; i < r; i++) { const s = f32(t.s + i); for (let j = 0; j < c; j++) a[i * c + j] = q[t.q + i * c + j] * s; }
        T[t.name] = a; nParams += r * c;
      } else {
        const n = t.shape[0], a = new Float64Array(n);
        for (let i = 0; i < n; i++) a[i] = f32(t.f + i);
        T[t.name] = a; nParams += n;
      }
    }
    const c = W.config, cfg = { V: c.vocab, T: c.ctx, d: c.d, L: c.layers, H: c.heads, dk: c.dHead, F: c.hidden };
    const layers = [];
    for (let l = 0; l < cfg.L; l++) {
      const g = k => T[`L${l}.${k}`];
      layers.push({ ln1g: g('ln1.g'), ln1b: g('ln1.b'), Wq: g('Wq'), bq: g('bq'), Wk: g('Wk'), bk: g('bk'), Wv: g('Wv'), bv: g('bv'), Wo: g('Wo'), bo: g('bo'), ln2g: g('ln2.g'), ln2b: g('ln2.b'), W1: g('W1'), b1: g('b1'), W2: g('W2'), b2: g('b2') });
    }
    return { cfg, tok: T.tok, pos: T.pos, lnfg: T['lnf.g'], lnfb: T['lnf.b'], layers, T, nParams, tokenizer: Tokenizer(W.tokenizer), meta: W.config, info: W.training || {} };
  }

  /* ---------- building blocks ---------- */
  // y = x W^T + b for n rows; W is [out, in] row-major
  function linear(X, n, din, W, b, dout) {
    const Y = new Float64Array(n * dout);
    for (let i = 0; i < n; i++) {
      const xo = i * din, yo = i * dout;
      for (let o = 0; o < dout; o++) {
        let s = b ? b[o] : 0; const wo = o * din;
        for (let k = 0; k < din; k++) s += X[xo + k] * W[wo + k];
        Y[yo + o] = s;
      }
    }
    return Y;
  }
  function layerNorm(X, n, d, g, b) {
    const Y = new Float64Array(n * d), XH = new Float64Array(n * d), MU = new Float64Array(n), VAR = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      let mu = 0; for (let k = 0; k < d; k++) mu += X[i * d + k]; mu /= d;
      let v = 0; for (let k = 0; k < d; k++) { const t = X[i * d + k] - mu; v += t * t; } v /= d;
      const r = 1 / Math.sqrt(v + LN_EPS);
      for (let k = 0; k < d; k++) { const h = (X[i * d + k] - mu) * r; XH[i * d + k] = h; Y[i * d + k] = h * g[k] + b[k]; }
      MU[i] = mu; VAR[i] = v;
    }
    return { Y, XH, MU, VAR };
  }
  const gelu = z => 0.5 * z * (1 + Math.tanh(GC * (z + 0.044715 * z * z * z)));
  const add = (a, b) => { const o = new Float64Array(a.length); for (let i = 0; i < a.length; i++) o[i] = a[i] + b[i]; return o; };
  function softmaxRow(s) { let m = -Infinity; for (const v of s) if (v > m) m = v; const e = Array.from(s, v => (v === -Infinity ? 0 : Math.exp(v - m))); let z = 0; for (const v of e) z += v; return e.map(v => v / z); }
  const row = (X, i, d) => X.subarray(i * d, (i + 1) * d);
  const norm = v => { let s = 0; for (let i = 0; i < v.length; i++) s += v[i] * v[i]; return Math.sqrt(s); };

  // the last ctx tokens: what the model can see
  const windowIds = (ids, T) => (ids.length > T ? ids.slice(ids.length - T) : ids.slice());

  /* ---------- the forward pass, keeping every intermediate ---------- */
  function forward(m, ids) {
    const { d, H, dk, F, V, T } = m.cfg, n = ids.length;
    if (!n) return null;
    if (n > T) throw new Error('forward: at most ' + T + ' tokens');
    const E = new Float64Array(n * d), P = new Float64Array(n * d);
    for (let i = 0; i < n; i++) for (let k = 0; k < d; k++) { E[i * d + k] = m.tok[ids[i] * d + k]; P[i * d + k] = m.pos[i * d + k]; }
    let X = add(E, P);
    const x0 = X, layers = [], sc = 1 / Math.sqrt(dk);
    for (let l = 0; l < m.cfg.L; l++) {
      const w = m.layers[l], xin = X;
      const ln1 = layerNorm(xin, n, d, w.ln1g, w.ln1b);
      const Q = linear(ln1.Y, n, d, w.Wq, w.bq, d), K = linear(ln1.Y, n, d, w.Wk, w.bk, d), Vv = linear(ln1.Y, n, d, w.Wv, w.bv, d);
      const S = [], att = [], heads = new Float64Array(n * d);
      for (let h = 0; h < H; h++) {
        const s = new Float64Array(n * n), a = new Float64Array(n * n), o = h * dk;
        for (let i = 0; i < n; i++) {
          let mx = -Infinity;
          for (let j = 0; j < n; j++) {
            if (j > i) { s[i * n + j] = -Infinity; continue; }
            let t = 0; for (let k = 0; k < dk; k++) t += Q[i * d + o + k] * K[j * d + o + k];
            t *= sc; s[i * n + j] = t; if (t > mx) mx = t;
          }
          let z = 0;
          for (let j = 0; j <= i; j++) { const e = Math.exp(s[i * n + j] - mx); a[i * n + j] = e; z += e; }
          for (let j = 0; j <= i; j++) a[i * n + j] /= z;
          for (let k = 0; k < dk; k++) { let t = 0; for (let j = 0; j <= i; j++) t += a[i * n + j] * Vv[j * d + o + k]; heads[i * d + o + k] = t; }
        }
        S.push(s); att.push(a);
      }
      const attOut = linear(heads, n, d, w.Wo, w.bo, d), xMid = add(xin, attOut);
      const ln2 = layerNorm(xMid, n, d, w.ln2g, w.ln2b);
      const pre = linear(ln2.Y, n, d, w.W1, w.b1, F), act = pre.map(gelu);
      const mlpOut = linear(act, n, F, w.W2, w.b2, d), xout = add(xMid, mlpOut);
      layers.push({ xin, ln1, Q, K, V: Vv, S, att, heads, attOut, xMid, ln2, pre, act, mlpOut, xout });
      X = xout;
    }
    const lnf = layerNorm(X, n, d, m.lnfg, m.lnfb);
    const logits = linear(lnf.Y, n, d, m.tok, null, V);   // tied head: the token embedding matrix
    return { n, ids: ids.slice(), d, H, dk, F, V, E, P, x0, layers, lnf, logits, xL: X };
  }
  const logitsAt = (f, i) => Array.from(row(f.logits, i, f.V));

  /* ---------- next-token distribution: temperature, then top-k, then top-p ---------- */
  // order: ids by descending scaled logit, ties to the lower id. topK 0 = off, topP 1 = off, temperature 0 = greedy.
  function distribution(logits, o) {
    o = o || {};
    const V = logits.length, T = o.temperature == null ? 1 : o.temperature, K = o.topK || 0, Pp = o.topP == null ? 1 : o.topP;
    const order = Array.from({ length: V }, (_, i) => i).sort((a, b) => (logits[b] - logits[a]) || (a - b));
    const base = softmaxRow(logits);                           // T = 1, nothing cut
    const greedy = T <= 0;
    const scaled = greedy ? Array.from(logits) : Array.from(logits, z => z / T);
    const probsT = greedy ? Array.from(logits, (_, i) => (i === order[0] ? 1 : 0)) : softmaxRow(scaled);
    const keepK = new Array(V).fill(true), keepP = new Array(V).fill(true);
    if (K > 0 && K < V) order.forEach((id, r) => { if (r >= K) keepK[id] = false; });
    // top-p on the distribution left after top-k (renormalized): keep the smallest prefix whose mass reaches p
    let zk = 0; order.forEach(id => { if (keepK[id]) zk += probsT[id]; });
    let cum = 0, crossed = false, pCut = -1;
    order.forEach((id, r) => {
      if (!keepK[id]) { keepP[id] = false; return; }
      if (crossed) { keepP[id] = false; return; }
      cum += probsT[id] / zk;
      if (Pp < 1 && cum >= Pp - 1e-12) { crossed = true; pCut = r; }
    });
    if (Pp >= 1) order.forEach(id => { keepP[id] = keepK[id]; });
    const kept = Array.from({ length: V }, (_, i) => (greedy ? i === order[0] : keepK[i] && keepP[i]));
    let z = 0; for (let i = 0; i < V; i++) if (kept[i]) z += probsT[i];
    const final = probsT.map((p, i) => (kept[i] ? p / z : 0));
    const nKept = kept.reduce((s, k) => s + (k ? 1 : 0), 0);
    return { temperature: T, topK: K, topP: Pp, greedy, order, base, scaled, probsT, keepK, keepP, kept, final, massKept: z, nKept, pCut };
  }
  // draw one token: inverse CDF over ids in rank order with u from the generator; greedy returns the top id
  function sample(dist, r) {
    if (dist.greedy) return dist.order[0];
    const u = r();
    let c = 0, last = dist.order[0];
    for (const id of dist.order) { if (!dist.kept[id]) continue; c += dist.final[id]; last = id; if (u < c) return id; }
    return last;
  }
  // generate n tokens from a prompt (ids); deterministic for a given seed
  function generate(m, ids, n, o, seed) {
    const r = M.rng(seed || 1), out = ids.slice();
    for (let s = 0; s < n; s++) {
      const w = windowIds(out, m.cfg.T), f = forward(m, w);
      out.push(sample(distribution(logitsAt(f, f.n - 1), o), r));
    }
    return out;
  }

  /* ---------- explain helpers (what the Inspector shows) ---------- */
  function explainCell(f, l, h, i, j) {
    const L = f.layers[l], d = f.d, dk = f.dk, o = h * dk, n = f.n;
    const q = Array.from(L.Q.subarray(i * d + o, i * d + o + dk)), k = Array.from(L.K.subarray(j * d + o, j * d + o + dk));
    let dot = 0; for (let t = 0; t < dk; t++) dot += q[t] * k[t];
    const scores = Array.from(L.S[h].subarray(i * n, (i + 1) * n)), alphas = Array.from(L.att[h].subarray(i * n, (i + 1) * n));
    const values = []; for (let jj = 0; jj <= i; jj++) values.push(Array.from(L.V.subarray(jj * d + o, jj * d + o + dk)));
    const v = j <= i ? values[j] : new Array(dk).fill(0);
    const contrib = v.map(t => t * (alphas[j] || 0));
    const out = Array.from(L.heads.subarray(i * d + o, i * d + o + dk));
    let Z = 0, mx = -Infinity; for (let jj = 0; jj <= i; jj++) if (scores[jj] > mx) mx = scores[jj];
    for (let jj = 0; jj <= i; jj++) Z += Math.exp(scores[jj] - mx);
    let ent = 0; for (let jj = 0; jj <= i; jj++) { const a = alphas[jj]; if (a > 0) ent -= a * Math.log(a); }
    return { masked: j > i, q, k, v, dot, scaled: dot / Math.sqrt(dk), scores, alphas, alpha: alphas[j], values, contrib, out, maxShift: mx, Zshift: Z, entropy: ent, maxEntropy: Math.log(i + 1), dk };
  }
  // layer norm of position i at a given site: 'ln1' / 'ln2' of block l, or the final one
  function explainLN(f, site, l, i) {
    const o = site === 'lnf' ? f.lnf : f.layers[l][site], d = f.d;
    const xin = site === 'lnf' ? f.xL : site === 'ln1' ? f.layers[l].xin : f.layers[l].xMid;
    return { x: Array.from(row(xin, i, d)), mu: o.MU[i], v: o.VAR[i], xhat: Array.from(row(o.XH, i, d)), y: Array.from(row(o.Y, i, d)) };
  }
  // the MLP at position i: the biggest hidden units and how much each adds to the stream
  function explainMLP(m, f, l, i, top) {
    const L = f.layers[l], F = f.F, d = f.d, W2 = m.layers[l].W2;
    const pre = Array.from(row(L.pre, i, F)), act = Array.from(row(L.act, i, F));
    const units = act.map((a, u) => { let s = 0; for (let k = 0; k < d; k++) { const t = a * W2[k * F + u]; s += t * t; } return { u, pre: pre[u], act: a, push: Math.sqrt(s) }; });
    units.sort((a, b) => b.push - a.push || a.u - b.u);
    const active = act.filter(a => a > 0).length;
    return { pre, act, top: units.slice(0, top || 8), active, out: Array.from(row(L.mlpOut, i, d)), in: Array.from(row(L.ln2.Y, i, d)) };
  }
  // the residual stream of position i: its length after each step and the length of what each sublayer added
  function explainResidual(f, i) {
    const d = f.d, st = [{ name: 'embedding', vec: Array.from(row(f.x0, i, d)), added: Array.from(row(f.x0, i, d)) }];
    f.layers.forEach((L, l) => {
      st.push({ name: `+ attention ${l + 1}`, vec: Array.from(row(L.xMid, i, d)), added: Array.from(row(L.attOut, i, d)), l, part: 'att' });
      st.push({ name: `+ MLP ${l + 1}`, vec: Array.from(row(L.xout, i, d)), added: Array.from(row(L.mlpOut, i, d)), l, part: 'mlp' });
    });
    st.forEach(s => { s.norm = norm(s.vec); s.addNorm = norm(s.added); });
    return st;
  }
  // the attention sublayer at position i: each head's output and its share after the output projection W_O
  function explainHeads(m, f, l, i) {
    const L = f.layers[l], d = f.d, dk = f.dk, Wo = m.layers[l].Wo, out = [];
    for (let h = 0; h < f.H; h++) {
      const o = h * dk, part = new Float64Array(d);
      for (let r = 0; r < d; r++) { let s = 0; for (let k = 0; k < dk; k++) s += Wo[r * d + o + k] * L.heads[i * d + o + k]; part[r] = s; }
      out.push({ h, head: Array.from(L.heads.subarray(i * d + o, i * d + o + dk)), proj: Array.from(part), projNorm: norm(part) });
    }
    return { heads: out, attOut: Array.from(row(L.attOut, i, d)), bias: Array.from(m.layers[l].bo) };
  }
  // how much each head of each block attends to the previous token, its own token and the first token (averaged)
  function headStats(f) {
    const n = f.n, res = [];
    f.layers.forEach(L => res.push(L.att.map(a => {
      let prev = 0, self = 0, first = 0, ent = 0, cnt = 0;
      for (let i = 1; i < n; i++) { prev += a[i * n + i - 1]; self += a[i * n + i]; first += a[i * n]; cnt++; for (let j = 0; j <= i; j++) { const t = a[i * n + j]; if (t > 0) ent -= t * Math.log(t); } }
      return cnt ? { prev: prev / cnt, self: self / cnt, first: first / cnt, entropy: ent / cnt } : { prev: 0, self: 1, first: 1, entropy: 0 };
    })));
    return res;
  }
  const entropy = p => { let s = 0; for (const t of p) if (t > 0) s -= t * Math.log(t); return s; };

  /* ---------- the explain modes (gpt.js: Inside a block, Why this token, Guess first) ---------- */
  // ids by descending logit (ties to the lower id), the first k with their softmax probability at T = 1 (no cuts)
  function topTokens(z, k) {
    const p = softmaxRow(z), order = Array.from({ length: z.length }, (_, i) => i).sort((a, b) => (z[b] - z[a]) || (a - b));
    return order.slice(0, k).map((id, r) => ({ id, z: z[id], p: p[id], rank: r + 1 }));
  }
  // the token with the highest logit other than t (ties to the lower id)
  function rivalOf(z, t) { let r = -1; for (let v = 0; v < z.length; v++) if (v !== t && (r < 0 || z[v] > z[r])) r = v; return r; }
  // one block for token i: the numbers drawn on the boxes of the block diagram
  function explainBlock(m, f, l, i) {
    const L = f.layers[l], d = f.d, dk = f.dk, n = f.n, F = f.F, sd = v => Math.sqrt(v + LN_EPS);
    const hs = explainHeads(m, f, l, i), heads = [];
    for (let h = 0; h < f.H; h++) {
      const o = h * dk, a = L.att[h];
      let j = 0; for (let jj = 1; jj <= i; jj++) if (a[i * n + jj] > a[i * n + j]) j = jj;
      heads.push({ h, q: norm(L.Q.subarray(i * d + o, i * d + o + dk)), k: norm(L.K.subarray(i * d + o, i * d + o + dk)), v: norm(L.V.subarray(i * d + o, i * d + o + dk)),
        top: j, w: a[i * n + j], out: norm(L.heads.subarray(i * d + o, i * d + o + dk)), proj: hs.heads[h].projNorm });
    }
    let active = 0; for (let u = 0; u < F; u++) if (L.act[i * F + u] > 0) active++;
    return {
      l, i, xin: norm(row(L.xin, i, d)), ln1: { mu: L.ln1.MU[i], sigma: sd(L.ln1.VAR[i]), out: norm(row(L.ln1.Y, i, d)) },
      q: norm(row(L.Q, i, d)), k: norm(row(L.K, i, d)), v: norm(row(L.V, i, d)), heads, cat: norm(row(L.heads, i, d)),
      attOut: norm(row(L.attOut, i, d)), xMid: norm(row(L.xMid, i, d)), ln2: { mu: L.ln2.MU[i], sigma: sd(L.ln2.VAR[i]), out: norm(row(L.ln2.Y, i, d)) },
      pre: norm(row(L.pre, i, F)), hidden: norm(row(L.act, i, F)), active, mlpOut: norm(row(L.mlpOut, i, d)), xout: norm(row(L.xout, i, d))
    };
  }
  // the residual stream of position i after the embedding and after every sublayer (1 + 2L states), and what each added
  function streams(f, i) {
    const d = f.d, out = [{ name: 'embedding', l: -1, part: 'emb', x: row(f.x0, i, d), added: row(f.x0, i, d) }];
    f.layers.forEach((L, l) => {
      out.push({ name: `attention ${l + 1}`, l, part: 'att', x: row(L.xMid, i, d), added: row(L.attOut, i, d) });
      out.push({ name: `MLP ${l + 1}`, l, part: 'mlp', x: row(L.xout, i, d), added: row(L.mlpOut, i, d) });
    });
    return out;
  }
  // logit lens: the final layer norm and the tied output layer applied to the stream at every depth (T = 1, no cuts).
  // Each depth is normalized with its own mean and variance, so the rows are separate readings and do not add up.
  function lens(m, f, i, o) {
    o = o || {};
    const k = o.top || 5, t = o.target, d = f.d;
    return streams(f, i).map(s => {
      const ln = layerNorm(Float64Array.from(s.x), 1, d, m.lnfg, m.lnfb), z = Array.from(linear(ln.Y, 1, d, m.tok, null, f.V)), p = softmaxRow(z);
      let rank = 1;
      if (t != null) for (let v = 0; v < z.length; v++) if (z[v] > z[t] || (z[v] === z[t] && v < t)) rank++;
      return { name: s.name, l: s.l, part: s.part, mu: ln.MU[0], sigma: Math.sqrt(ln.VAR[0] + LN_EPS), top: topTokens(z, k), entropy: entropy(p),
        target: t != null ? { id: t, z: z[t], p: p[t], rank } : null };
    });
  }
  // why token t beats its rival r (default: the best other token) at position i: direct logit attribution with the final
  // layer norm's scale frozen at its actual value sigma. Centering is linear and the stream is the sum of what was added, so
  //   z_t - z_r = sum over parts u of (g * (u - mean(u)) / sigma) . (e_t - e_r)  +  b . (e_t - e_r)   exactly.
  // Removing a part would also change sigma, so a part is its share at the actual scale, not the effect of removing it.
  function attribution(m, f, i, t, r) {
    const d = f.d, z = row(f.logits, i, f.V);
    if (r == null) r = rivalOf(z, t);
    const sigma = Math.sqrt(f.lnf.VAR[i] + LN_EPS), dir = new Float64Array(d);
    for (let k = 0; k < d; k++) dir[k] = m.tok[t * d + k] - m.tok[r * d + k];
    const share = u => { let mu = 0; for (let k = 0; k < d; k++) mu += u[k]; mu /= d; let s = 0; for (let k = 0; k < d; k++) s += m.lnfg[k] * (u[k] - mu) * dir[k]; return s / sigma; };
    const parts = streams(f, i).map(s => ({ name: s.name, l: s.l, part: s.part, value: share(s.added) }));
    let bias = 0; for (let k = 0; k < d; k++) bias += m.lnfb[k] * dir[k];
    const total = parts.reduce((a, p) => a + p.value, 0) + bias;
    return { t, r, sigma, mu: f.lnf.MU[i], parts, bias, total, gap: z[t] - z[r], zt: z[t], zr: z[r] };
  }

  return { LN_EPS, Tokenizer, load, forward, linear, layerNorm, gelu, softmaxRow, windowIds, logitsAt, distribution, sample, generate, explainCell, explainLN, explainMLP, explainResidual, explainHeads, headStats, entropy, norm, b64,
    topTokens, rivalOf, explainBlock, streams, lens, attribution };
});
