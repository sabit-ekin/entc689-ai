// Section 5.7: run the c5tsne widget's own algorithms (site/js/widgets-ch05b.js) in node and save the numbers the
// prose quotes about the two simulations, so none of them is typed by hand.
//     cd tools/figures && node sim57.js        (writes sim57.json; layout57.py reads it)
const L = require('../../site/js/widgets-ch05b.js');
const fs = require('fs');

function run(kind, perp, seed) {          // exactly what the widget does on load: data seed 4, 400 steps
  const data = L.tsneData(kind, 4), n = data.X.length, D2 = L.sqDists(data.X);
  const P0 = L.pcaFit(data.X), Z = L.pcaScores(data.X, P0, 2), pcaY = new Float64Array(2 * n);
  Z.forEach((z, i) => { pcaY[2 * i] = z[0]; pcaY[2 * i + 1] = z[1]; });
  const P = L.tsneP(D2, n, perp).P, st = L.tsneInit(n, seed);
  for (let i = 0; i < L.TSNE.total; i++) L.tsneStep(st, P);
  return { data, n, pcaY, Y: st.Y, evr: (P0.values[0] + P0.values[1]) / P0.total,
           pcaKept: L.knnKept(D2, pcaY, n, 10), tsneKept: L.knnKept(D2, st.Y, n, 10), kl: st.kl };
}
function groups(r, Y) {                   // per true group: centroid and RMS radius in plot units
  const out = [];
  for (let k = 0; k < 3; k++) {
    const idx = r.data.labels.map((l, i) => l === k ? i : -1).filter(i => i >= 0);
    const cx = idx.reduce((s, i) => s + Y[2 * i], 0) / idx.length, cy = idx.reduce((s, i) => s + Y[2 * i + 1], 0) / idx.length;
    const rad = Math.sqrt(idx.reduce((s, i) => s + (Y[2 * i] - cx) ** 2 + (Y[2 * i + 1] - cy) ** 2, 0) / idx.length);
    out.push({ cx, cy, rad });
  }
  const d = (a, b) => Math.hypot(out[a].cx - out[b].cx, out[a].cy - out[b].cy);
  return { rad: out.map(o => o.rad), d01: d(0, 1), d02: d(0, 2), d12: d(1, 2) };
}
const res = {};
const c20 = run('clusters', 20, 1), c2 = run('clusters', 2, 1);
res.clusters = { evr: c20.evr, pcaKept: c20.pcaKept, kept20: c20.tsneKept, kept2: c2.tsneKept,
                 seeds: [1, 2, 3].map(s => run('clusters', 20, s).tsneKept) };
const u = run('unequal', 20, 1);
res.unequal = { evr: u.evr, tsne: groups(u, u.Y), pca: groups(u, u.pcaY) };
const roll = run('roll', 20, 1);
res.roll = { evr: roll.evr, pcaKept: roll.pcaKept, tsneKept: roll.tsneKept };
fs.writeFileSync(__dirname + '/sim57.json', JSON.stringify(res, null, 1));
console.log(JSON.stringify(res, null, 1));
