// Section 11.12 (a tiny GPT from scratch): every run of the section, made with the code of the widgets (W.c11lib12).
// Run by fig1112.py (it prints one JSON object), which checks the model against NumPy and draws the figures.
const L = require('../../site/js/widgets-ch11l.js');
const S = L.SETS, out = {};
const lossesOf = (tr, set) => ({ t: L.spreadLoss(tr.m, set.train, 32), v: L.spreadLoss(tr.m, set.val, 32) });
// the loss at each of the 16 positions of a window, averaged over every second window of a sequence
function posLoss(m, seq) {
  const T = m.cfg.T, acc = new Array(T).fill(0); let k = 0;
  for (let a = 0; a + T < seq.length; a += 2) {
    const x = seq.slice(a, a + T), f = m.forward(x);
    for (let t = 0; t < T; t++) acc[t] -= Math.log(m.probsAt(f.logits, t)[seq[a + t + 1]]);
    k++;
  }
  return acc.map(v => v / k);
}
const sampleAt = (m, s) => L.decode(m.generate(L.encode('the '), 56, 1, L.rng(5 + s)));   // the sample the widget shows at step s

// ---------------- the vocabulary, the model size, the start
out.chars = L.CHARS.join('');
out.langText = L.decode(S.lang.train); out.langVal = L.decode(S.lang.val); out.storyTrain = L.decode(S.story.train); out.storyVal = L.decode(S.story.val);
const m0 = L.GPT({}, 1);
out.nParams = m0.nParams;
out.params = m0.P.map(p => [p.name, p.shape]);
const x0 = S.lang.train.slice(0, 16), y0 = S.lang.train.slice(1, 17);
out.window = { x: L.decode(x0), y: L.decode(y0) };
out.initLoss = m0.loss(x0, y0);
out.langTrainChars = S.lang.train.length; out.langValChars = S.lang.val.length;
out.storyChars = L.DATA.length; out.storyTrainChars = S.story.train.length; out.storyValChars = S.story.val.length;
out.entropy = L.langEntropy();
out.bigram = { langTrain: L.bigram(S.lang.train).nll(S.lang.train), langVal: L.bigram(S.lang.train).nll(S.lang.val),
  storyTrain: L.bigram(S.story.train).nll(S.story.train), storyVal: L.bigram(S.story.train).nll(S.story.val) };

// ---------------- gradient check: every tensor, mask on, mask off, and the distillation loss
function gradcheck(cfg, soft) {
  const m = L.GPT(Object.assign({ T: 8, d: 8, H: 2, L: 2, F: 16 }, cfg), 3), u = L.rng(99);
  m.P.forEach(p => { for (let i = 0; i < p.w.length; i++) p.w[i] += 0.05 * (u() - 0.5); });
  const x = L.DATA.slice(5, 13), y = L.DATA.slice(6, 14), V = m.cfg.V;
  let q = null;
  if (soft) { q = new Float64Array(8 * V); for (let t = 0; t < 8; t++) { let z = 0; for (let j = 0; j < V; j++) { q[t * V + j] = u(); z += q[t * V + j]; } for (let j = 0; j < V; j++) q[t * V + j] /= z; } }
  const a = soft ? 0.6 : 0;
  m.zeroGrad(); m.backward(x, y, 1, q, a);
  let worst = 0, n = 0;
  m.P.forEach(p => { for (let k = 0; k < Math.min(p.w.length, 6); k++) {
    const i = Math.floor(u() * p.w.length), h = 1e-5, w0 = p.w[i];
    p.w[i] = w0 + h; const lp = m.loss(x, y, q, a); p.w[i] = w0 - h; const lm = m.loss(x, y, q, a); p.w[i] = w0;
    const num = (lp - lm) / (2 * h), an = p.g[i]; n++;
    worst = Math.max(worst, Math.abs(num - an) / Math.max(1e-8, Math.abs(num) + Math.abs(an)));
  } });
  return { worst, n, tensors: m.P.length };
}
out.gradcheck = { mask: gradcheck({ mask: true }), nomask: gradcheck({ mask: false }), soft: gradcheck({ mask: true }, true) };

// ---------------- a model after 100 steps, its weights and its logits on one window, for the NumPy cross-check
for (const mask of [true, false]) {
  const tr = L.Trainer({ H: 2, mask }, { train: S.lang.train, val: S.lang.val, seed: 1 });
  for (let s = 0; s < 100; s++) tr.stepOnce();
  const x = S.lang.val.slice(10, 26), y = S.lang.val.slice(11, 27), f = tr.m.forward(x);
  out[mask ? 'check' : 'checkNoMask'] = { W: Object.fromEntries(tr.m.P.map(p => [p.name, Array.from(p.w)])), cfg: tr.m.cfg, x, y,
    loss: tr.m.loss(x, y), logits: Array.from(f.logits), att: f.blocks[0].att.map(a => Array.from(a)) };
}

// ---------------- the main run (as in the simulation): the toy language, 2 heads, 1500 steps
const STEPS = [0, 25, 50, 75, 100, 150, 200, 250, 300, 400, 500, 600, 750, 1000, 1250, 1500], SAMP = [0, 50, 100, 150, 250, 500, 1500];
const main = L.Trainer({ H: 2 }, { train: S.lang.train, val: S.lang.val, seed: 1 });
out.main = { hist: [], samples: {}, exact: {} };
let t0 = Date.now(), look = null;
for (let s = 0; s <= 1500; s++) {
  if (STEPS.includes(s)) out.main.hist.push(Object.assign({ s }, lossesOf(main, S.lang)));
  if (SAMP.includes(s)) out.main.samples[s] = sampleAt(main.m, s);
  if (s === 600) {             // the inspector's model is this one at step 600
    look = {};
    for (const p of ['the ', 'the fox ', 'the cat sat ', 'the dog looked ', 'the bird ran to the ', 'the cat sat on the mat . the ']) {
      const ids = L.encode(p).slice(-16), ctx = L.decode(ids), f = main.m.forward(ids), N = ids.length, last = N - 1;
      const pr = Array.from(main.m.probsAt(f.logits, last)).map((q, j) => [L.CHARS[j], q]).sort((a, b) => b[1] - a[1]).slice(0, 4);
      const heads = f.blocks[0].att.map(A => { let b = 0; for (let s2 = 0; s2 <= last; s2++) if (A[last * N + s2] > A[last * N + b]) b = s2; return { ch: ctx[b], back: last - b, w: A[last * N + b] }; });
      look[p] = { ctx, top: pr, heads };
    }
  }
  if (s === 300) out.main.exact[300] = { t: main.evalTrain(1), v: main.evalVal(1) };
  if (s < 1500) main.stepOnce();
}
out.main.msPerStep = (Date.now() - t0) / 1500;
out.main.exact[1500] = { t: main.evalTrain(1), v: main.evalVal(1) };
out.main.pos = posLoss(main.m, S.lang.val);
out.look = look;
// the teacher (the main model) at the animal slot: after "... . the "
{
  const ids = L.encode('the cat sat on the mat . the ').slice(-16), f = main.m.forward(ids);
  const pr = main.m.probsAt(f.logits, ids.length - 1);
  out.animalSlot = Object.fromEntries(['c', 'd', 'b', 'f'].map(c => [c, pr[L.STOI[c]]]));
}

// ---------------- the same model without the causal mask
const nm = L.Trainer({ H: 2, mask: false }, { train: S.lang.train, val: S.lang.val, seed: 1 });
out.nomask = { hist: [] };
out.nomask.samples = {};
const SENT = /the (cat|dog|bird|fox) (sat on|ran to|looked at) the (mat|tree|house|road) \./;
for (let s = 0; s <= 1000; s++) {
  if (s <= 600 && s % 25 === 0) out.nomask.hist.push(Object.assign({ s }, lossesOf(nm, S.lang)));
  if (s === 600) { out.nomask.pos = posLoss(nm.m, S.lang.val); out.nomask.exactVal = nm.evalVal(1); }
  if (s >= 200 && s % 50 === 0) out.nomask.samples[s] = sampleAt(nm.m, s);
  if (s < 1000) nm.stepOnce();
}
out.nomask.sample = out.nomask.samples[700];
out.nomask.nSamples = Object.keys(out.nomask.samples).length;
out.nomask.nSentence = Object.values(out.nomask.samples).filter(t => SENT.test(t.slice(4))).length;
out.main600 = out.main.hist.filter(h => h.s <= 600);

// ---------------- too little text: the story of 11.9
const st = L.Trainer({ H: 2 }, { train: S.story.train, val: S.story.val, seed: 1 });
out.story = { hist: [] };
for (let s = 0; s <= 1500; s++) { if (s % 50 === 0) out.story.hist.push(Object.assign({ s }, lossesOf(st, S.story))); if (s < 1500) st.stepOnce(); }
out.story.sample = sampleAt(st.m, 1500);
out.story.best = out.story.hist.reduce((b, h) => (h.v < b.v ? h : b));

// ---------------- distillation: a student of 1,434 parameters, plain labels or the teacher's probabilities
const V = main.m.cfg.V;
function soft(x) { const f = main.m.forward(x), q = new Float64Array(x.length * V); for (let t = 0; t < x.length; t++) q.set(main.m.probsAt(f.logits, t), t * V); return q; }
out.distill = { cfg: { d: 8, H: 2, F: 32 }, teacherVal: out.main.exact[1500].v, runs: [] };
for (const seed of [2, 3, 4, 5]) {
  const row = { seed };
  for (const [k, alpha] of [['hard', 0], ['soft', 1]]) {
    const s = L.Trainer(out.distill.cfg, { train: S.lang.train, val: S.lang.val, seed, alpha });
    for (let i = 0; i < 400; i++) s.stepOnce(alpha ? soft : null);
    row[k] = s.evalVal(2); row.params = s.m.nParams;
  }
  out.distill.runs.push(row);
}
console.log(JSON.stringify(out));
