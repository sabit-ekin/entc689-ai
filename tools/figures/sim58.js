// Section 5.8: run the c5anomaly widget's own algorithms (site/js/widgets-ch05b.js) in node and save the numbers the
// prose quotes about the simulation, so none of them is typed by hand. Also checks the claims on other data seeds.
//     cd tools/figures && node sim58.js        (writes sim58.json; layout58.py reads it)
const L = require('../../site/js/widgets-ch05b.js');
const fs = require('fs');
const GAP = 117, PAIR = [118, 119];       // planted outliers: index 112 + (0..7); #5 sits in the gap, #6 and #7 side by side

function run(seed) {                      // exactly what the widget does: anomalyData(seed), 100 trees with seed 7
  const data = L.anomalyData(seed), X = data.X, lab = data.label, n = X.length;
  const rank = (s, i) => s.filter(v => v > s[i]).length + 1;
  const z = L.zScores(X), k5 = L.knnScores(X, 5), k1 = L.knnScores(X, 1), forest = L.isoForest(X, 100, 7);
  const pz = L.prAt(z, lab, 2.5), p5 = L.prAt(k5, lab, 1), p1 = L.prAt(k1, lab, 1);
  const missed1 = lab.map((l, i) => l && k1[i] < 1 ? i : -1).filter(i => i >= 0);
  // can any z threshold catch the gap point without flagging (nearly) everything? flagged count at s >= z[GAP]
  const zAll = z.filter(v => v >= z[GAP]).length;
  // splits needed by one random tree (the widget's default splitSeed 1) to isolate each point
  const splits = i => L.isoSplits(X, i, L.mulberry32(1000 * i + 1)).splits.length;
  const far = [112, 113, 114, 115, 116].map(splits), normal = [];
  for (let i = 0; i < 112; i++) normal.push(splits(i));
  normal.sort((a, b) => a - b);
  const iso = forest.scores, gapIso = rank(iso, GAP);
  return {
    n, z: { tp: pz.tp, fp: pz.fp, gapRank: rank(z, GAP), gapAll: zAll },
    k5: { tp: p5.tp, fp: p5.fp, gapRank: rank(k5, GAP) }, k1: { tp: p1.tp, fp: p1.fp, missed: missed1 },
    iso: { gapRank: gapIso, farSplits: far, normalMedian: normal[56], normalQ: [normal[28], normal[84]],
           depthFar: [112, 113, 114, 115, 116].map(i => forest.depth[i]),
           depthNormal: forest.depth.slice(0, 112).reduce((s, v) => s + v, 0) / 112 },
    // which score rates the gap point as the most normal of all n points?
    lowest: { z: rank(z, GAP) === n, k5: rank(k5, GAP) === n, iso: gapIso === n },
  };
}
const res = { seed2: run(2), seeds: {} };
for (const s of [3, 4, 5, 6]) {
  const r = run(s);
  res.seeds[s] = { zMissesGap: r.z.gapRank > 100, k5All: r.k5.tp === 8, k5fp: r.k5.fp, k1LosesPair: PAIR.every(i => r.k1.missed.includes(i)), isoGapRank: r.iso.gapRank };
}
fs.writeFileSync(__dirname + '/sim58.json', JSON.stringify(res, null, 1));
console.log(JSON.stringify(res, null, 1));
