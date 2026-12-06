/* Playgrounds: "Your data", the part with no DOM (window.PGA.data; node can load it, see tools/play_tests/test_data.py).
   Reads pasted or uploaded tables (CSV, TSV, semicolons), finds the column types, and turns the columns a lab
   asks for into points in the box [-0.9, 0.9]^2 with class labels 0, 1, 2. Nothing here leaves the browser.

     parse(text)              → { header, rows, delim, hasHeader, notes }      rows are arrays of strings
     describe(table)          → [{ i, name, numeric, nNum, nMissing, nText, levels }]
     guess(cols)              → { label, x, y }  a sensible first choice of columns
     build(table, spec)       → { X, y, classes, axes, pca, full, report, notes }  or { error }
                                spec.kind: 'class' (default: a label with 2 to maxClasses classes),
                                'points' (no answer: spec.label = -1 for none, or a column only to color groups),
                                'target' (regression: spec.label = the number to predict, drawn as the vertical
                                axis, against spec.x or its first principal component 'pca')
                                full = { Z, names }: every number column of the rows used, standardized (mean 0,
                                variance 1), for labs that work in more than two dimensions
     toCSV(header, rows)      → text
*/
(function (root, factory) {
  const node = typeof module === 'object' && module.exports;
  const A = factory(node ? require('./pgmath.js') : root.PGM);
  if (node) module.exports = A; else (root.PGA = root.PGA || {}).data = A;
})(typeof self !== 'undefined' ? self : this, function (M) {
  'use strict';
  const MISSING = new Set(['', 'na', 'n/a', 'nan', 'null', 'none', '?', 'missing', '#n/a']);
  const NUM = /^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$/;
  const isMissing = s => MISSING.has(String(s).trim().toLowerCase());
  const isNum = s => NUM.test(String(s).trim());
  const LIMIT = { lines: 50000, cols: 200 };

  /* ---------- parsing ---------- */
  // split one table into records, honoring quotes ("a, b" stays one cell; "" is a quote inside quotes)
  function splitRecords(text, delim) {
    const out = []; let row = [], cell = '', q = false;
    for (let i = 0; i < text.length; i++) {
      const ch = text[i];
      if (q) {
        if (ch === '"') { if (text[i + 1] === '"') { cell += '"'; i++; } else q = false; }
        else cell += ch;
      } else if (ch === '"' && cell.trim() === '') { q = true; cell = ''; }
      else if (ch === delim) { row.push(cell); cell = ''; }
      else if (ch === '\n' || ch === '\r') {
        if (ch === '\r' && text[i + 1] === '\n') i++;
        row.push(cell); out.push(row); row = []; cell = '';
        if (out.length > LIMIT.lines) break;
      } else cell += ch;
    }
    if (cell !== '' || row.length) { row.push(cell); out.push(row); }
    return out.map(r => r.map(c => c.trim())).filter(r => r.some(c => c !== ''));
  }
  // the delimiter that splits the first lines into the same number of cells (the most cells wins)
  function sniff(text) {
    const lines = text.split(/\r\n|\n|\r/).filter(l => l.trim()).slice(0, 12);
    let best = ',', bestScore = -1;
    for (const d of [',', '\t', ';', '|']) {
      const counts = lines.map(l => { let n = 0, q = false; for (const ch of l) { if (ch === '"') q = !q; else if (ch === d && !q) n++; } return n; });
      const lo = Math.min(...counts), same = counts.every(c => c === counts[0]);
      const score = lo === 0 ? -1 : lo + (same ? 1000 : 0);
      if (score > bestScore) { bestScore = score; best = d; }
    }
    return best;
  }
  function parse(text, o) {
    o = o || {};
    text = String(text || '').replace(/^﻿/, '');
    if (!text.trim()) return { error: 'The table is empty.' };
    const delim = o.delim || sniff(text), notes = [];
    let rows = splitRecords(text, delim);
    if (rows.length > LIMIT.lines) { rows = rows.slice(0, LIMIT.lines); notes.push(`Only the first ${LIMIT.lines} lines were read.`); }
    // the width most rows have (a tie goes to the first row, usually the header)
    const freq = new Map(); rows.forEach(r => freq.set(r.length, (freq.get(r.length) || 0) + 1));
    let w = rows[0].length; freq.forEach((n, len) => { if (n > freq.get(w)) w = len; });
    if (w > LIMIT.cols) { w = LIMIT.cols; notes.push(`Only the first ${LIMIT.cols} columns were read.`); }
    if (w < 2 && rows.length) return { error: 'Only one column was found. Separate the columns with commas, tabs or semicolons.' };
    let ragged = 0;
    rows = rows.map(r => { if (r.length !== w) ragged++; return r.length >= w ? r.slice(0, w) : r.concat(Array(w - r.length).fill('')); });
    // decimal commas (1,5) are common with semicolon-separated files
    if (delim === ';' && rows.some(r => r.some(c => /^[+-]?\d+,\d+$/.test(c)))) { rows = rows.map(r => r.map(c => (/^[+-]?\d+,\d+$/.test(c) ? c.replace(',', '.') : c))); notes.push('Decimal commas (1,5) were read as decimal points (1.5).'); }
    // a header row: the first row has no numbers, or a word above a column of numbers
    const first = rows[0], below = rows.slice(1, 30);
    const numCol = j => below.length && below.filter(r => isNum(r[j])).length >= 0.8 * below.filter(r => !isMissing(r[j])).length && below.some(r => isNum(r[j]));
    const hasHeader = first.every(c => !isNum(c)) || (rows.length > 1 && first.some((c, j) => !isNum(c) && !isMissing(c) && numCol(j)));
    let header = hasHeader ? first.slice() : first.map((_, j) => 'column ' + (j + 1));
    if (hasHeader) rows = rows.slice(1);
    const seen = {};
    header = header.map((h, j) => { let n = h || 'column ' + (j + 1); if (seen[n]) n += ' (' + (++seen[n]) + ')'; else seen[n] = 1; return n; });
    if (ragged) notes.push(`${ragged} row${ragged === 1 ? ' had' : 's had'} a different number of cells and ${ragged === 1 ? 'was' : 'were'} padded or cut to ${w}.`);
    if (!rows.length) return { error: 'There are no data rows under the header.' };
    return { header, rows, delim, hasHeader, notes };
  }

  /* ---------- columns ---------- */
  function describe(t) {
    return t.header.map((name, i) => {
      let nNum = 0, nMissing = 0, nText = 0; const lv = new Map();
      for (const r of t.rows) {
        const c = r[i];
        if (isMissing(c)) { nMissing++; continue; }
        if (isNum(c)) nNum++; else nText++;
        if (lv.size <= 1000) lv.set(c, (lv.get(c) || 0) + 1);
      }
      const numeric = nNum > 0 && nText <= 0.02 * (nNum + nText);
      return { i, name, numeric, nNum, nMissing, nText, levels: [...lv.entries()], unique: lv.size };
    });
  }
  // label: the last text column with 2 to 20 values, else the last column with at most 10 values
  function guess(cols) {
    const few = c => c.unique >= 2 && c.unique <= 20;
    let lab = [...cols].reverse().find(c => !c.numeric && few(c)) || [...cols].reverse().find(c => c.unique >= 2 && c.unique <= 10);
    const nums = cols.filter(c => c.numeric && (!lab || c.i !== lab.i));
    return { label: lab ? lab.i : null, x: nums[0] ? nums[0].i : null, y: nums[1] ? nums[1].i : null };
  }

  /* ---------- PCA on standardized columns ---------- */
  function pca2(Z, names) {
    const n = Z.length, d = Z[0].length;
    const mu = M.zeros(d), sd = M.zeros(d);
    for (const r of Z) for (let j = 0; j < d; j++) mu[j] += r[j] / n;
    for (const r of Z) for (let j = 0; j < d; j++) sd[j] += (r[j] - mu[j]) ** 2 / n;
    for (let j = 0; j < d; j++) sd[j] = Math.sqrt(sd[j]);
    const S = Z.map(r => r.map((v, j) => (v - mu[j]) / sd[j]));
    const R = M.zeros(d, d);
    for (const r of S) for (let a = 0; a < d; a++) for (let b = a; b < d; b++) R[a][b] += r[a] * r[b] / n;
    for (let a = 0; a < d; a++) for (let b = 0; b < a; b++) R[a][b] = R[b][a];
    const E = M.eigSym(R), tot = E.values.reduce((s, v) => s + Math.max(0, v), 0);
    const W = [0, 1].map(k => { const w = E.vectors.map(r => r[k]); let big = 0; w.forEach((v, j) => { if (Math.abs(v) > Math.abs(w[big])) big = j; }); return w[big] < 0 ? w.map(v => -v) : w; });
    const scores = S.map(r => W.map(w => M.dot(w, r)));
    return { scores, names, mean: mu, sd, W, explained: [E.values[0] / tot, E.values[1] / tot], values: E.values };
  }

  /* ---------- build the points a lab uses ---------- */
  /* spec: { label (column index), x, y (column indexes, or x = 'pca' to use the first two principal components of all
     numeric columns), keep (class names to keep, at most maxClasses; default the most frequent), maxClasses (3),
     maxRows (300), seed, scale ('each': each axis fills the box; 'same': one scale for both axes, keeps the shape) } */
  function build(t, spec) {
    const kind = spec.kind || 'class';
    if (kind === 'target') return buildTarget(t, spec);
    if (kind === 'points' && !(spec.label >= 0)) {
      // no label: one group holding every row (a constant column added at the end)
      const t2 = { header: t.header.concat(['(all rows)']), rows: t.rows.map(r => r.concat(['all'])) };
      const out = build(t2, Object.assign({}, spec, { label: t.header.length, keep: ['all'], maxClasses: 1, unlabeled: true }));
      if (!out.error) { out.classes = []; out.counts = []; out.unlabeled = true; }
      return out;
    }
    const cols = describe(t), notes = [], maxC = spec.maxClasses || 3, maxRows = spec.maxRows || 300;
    const lab = cols[spec.label];
    if (!lab) return { error: 'Choose the column that holds the class of each row.' };
    const usePca = spec.x === 'pca';
    let feats = usePca ? cols.filter(c => c.numeric && c.i !== lab.i).map(c => c.i) : [spec.x, spec.y];
    if (!usePca) {
      const others = cols.filter(c => c.numeric && c.i !== lab.i);
      if (others.length < 2) return { error: others.length ? `Only one column besides the label holds numbers (“${others[0].name}”); a plane needs two. Text cells such as “1,5” or “12 kg” do not count as numbers.` : 'No column besides the label holds numbers. Text cells such as “1,5” or “12 kg” do not count as numbers.' };
      for (const [k, j] of [['horizontal', spec.x], ['vertical', spec.y]]) {
        const c = cols[j];
        if (!c) return { error: `Choose a column for the ${k} axis.` };
        if (!c.numeric) return { error: `“${c.name}” holds text, not numbers, so it cannot be an axis.` };
        if (c.i === lab.i) return { error: `“${c.name}” is the class label; choose another column for the ${k} axis.` };
      }
      if (spec.x === spec.y) return { error: 'Choose two different columns for the two axes.' };
    } else if (feats.length < 2) return { error: 'Principal components need at least two numeric columns besides the label.' };
    // classes: in order of first appearance; keep the most frequent ones when there are too many
    const order = [], cnt = new Map();
    for (const r of t.rows) { const v = r[lab.i]; if (isMissing(v)) continue; if (!cnt.has(v)) { order.push(v); cnt.set(v, 0); } cnt.set(v, cnt.get(v) + 1); }
    if (order.length < 2 && !spec.unlabeled) return { error: `“${lab.name}” has ${order.length ? 'only one value' : 'no values'}; ${kind === 'points' ? 'groups need' : 'a classifier needs'} at least two classes.` };
    if (lab.numeric && order.length > 20) return { error: `“${lab.name}” has ${order.length} different numbers, so it looks like a measurement, not a class. Choose a column with a few classes.` };
    let keep = (spec.keep || []).filter(v => cnt.has(v)).slice(0, maxC);
    if (keep.length < Math.min(2, maxC)) keep = [...order].sort((a, b) => cnt.get(b) - cnt.get(a)).slice(0, maxC);
    keep = order.filter(v => keep.includes(v));
    if (order.length > keep.length) notes.push(`${order.length} classes were found; this lab shows ${maxC} at a time, so ${order.length - keep.length} ${order.length - keep.length === 1 ? 'class was' : 'classes were'} left out (${order.filter(v => !keep.includes(v)).slice(0, 4).join(', ')}${order.length - keep.length > 4 ? ', …' : ''}).`);
    // rows: drop those with a missing or non-numeric feature, or a class that is not kept
    let bad = 0, other = 0; const R = [], Y = [], S = [];
    t.rows.forEach((r, ri) => {
      const v = r[lab.i];
      if (isMissing(v)) { bad++; return; }
      const c = keep.indexOf(v); if (c < 0) { other++; return; }
      const z = feats.map(j => (isNum(r[j]) ? +r[j] : NaN));
      if (z.some(Number.isNaN)) { bad++; return; }
      R.push(z); Y.push(c); S.push(ri);
    });
    if (bad) notes.push(`${bad} row${bad === 1 ? '' : 's'} with a missing or non-numeric value ${bad === 1 ? 'was' : 'were'} skipped.`);
    if (other) notes.push(`${other} row${other === 1 ? '' : 's'} of the left-out classes ${other === 1 ? 'was' : 'were'} skipped.`);
    const per = keep.map((_, c) => Y.filter(v => v === c).length);
    const few = keep.filter((_, c) => per[c] < 3);
    if (kind === 'class' && few.length && !per.some(n => n === 0)) notes.push(`${few.map(v => `“${v}”`).join(' and ')} ${few.length === 1 ? 'has' : 'have'} fewer than 3 rows; discriminant analysis needs at least 3 per class, and every model learns little from so few.`);
    if (per.some(n => n === 0)) return { error: `After skipping rows, class “${keep[per.findIndex(n => n === 0)]}” has no rows left.` };
    // more rows than the lab can refit live: a random sample with the same class shares
    let idx = R.map((_, i) => i);
    const from = idx.length;
    if (from > maxRows) {
      const rnd = M.rng(spec.seed || 1), pick = [];
      keep.forEach((_, c) => {
        const ic = idx.filter(i => Y[i] === c);
        for (let i = ic.length - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [ic[i], ic[j]] = [ic[j], ic[i]]; }
        pick.push(...ic.slice(0, Math.max(1, Math.round(ic.length * maxRows / from))));
      });
      idx = pick.sort((a, b) => a - b).slice(0, maxRows);
      notes.push(`The table has ${from} usable rows; a random ${idx.length} of them (same class shares) are shown, so every model can refit while you drag.`);
    }
    let Z = idx.map(i => R[i]); const y = idx.map(i => Y[i]);
    let pca = null, names;
    if (usePca) {
      const sd0 = feats.map((_, j) => { const m = Z.reduce((s, r) => s + r[j], 0) / Z.length; return Math.sqrt(Z.reduce((s, r) => s + (r[j] - m) ** 2, 0) / Z.length); });
      const live = feats.map((_, j) => j).filter(j => sd0[j] > 1e-12);
      if (live.length < feats.length) notes.push(`${feats.length - live.length} constant column${feats.length - live.length === 1 ? ' was' : 's were'} left out of the principal components.`);
      if (live.length < 2) return { error: 'Principal components need at least two numeric columns that vary.' };
      pca = pca2(Z.map(r => live.map(j => r[j])), live.map(j => cols[feats[j]].name));
      Z = pca.scores;
      names = [`PC1 (${(100 * pca.explained[0]).toFixed(0)}% of the variance)`, `PC2 (${(100 * pca.explained[1]).toFixed(0)}%)`];
    } else names = [cols[spec.x].name, cols[spec.y].name];
    // into the box: s = a·v + b on each axis
    const lo = [0, 1].map(j => Math.min(...Z.map(r => r[j]))), hi = [0, 1].map(j => Math.max(...Z.map(r => r[j])));
    for (const j of [0, 1]) if (!(hi[j] - lo[j] > 1e-12)) return { error: `“${names[j]}” has the same value in every row, so the points would sit on a line.` };
    const scale = spec.scale || (usePca ? 'same' : 'each');
    const span = scale === 'same' ? [0, 1].map(() => Math.max(hi[0] - lo[0], hi[1] - lo[1])) : [hi[0] - lo[0], hi[1] - lo[1]];
    const axes = [0, 1].map(j => { const a = 1.8 / span[j], b = -a * (lo[j] + hi[j]) / 2; return { name: names[j], a, b, lo: lo[j], hi: hi[j] }; });
    const X = Z.map(r => [axes[0].a * r[0] + axes[0].b, axes[1].a * r[1] + axes[1].b]);
    // an axis that never varies inside a class gives every class a flat (singular) covariance
    if (kind === 'class') for (const j of [0, 1]) if (keep.every((_, c) => { const v = X.filter((_, i) => y[i] === c).map(p => p[j]); return Math.max(...v) - Math.min(...v) < 1e-12; })) notes.push(`“${names[j]}” has one value per class, so it gives the answer away by itself, and discriminant analysis (LDA, QDA) cannot fit a covariance to it.`);
    // exact duplicates are common in real data (rounded measurements): say so, since the plane shows them as one point
    const seen = new Set(); let dup = 0; X.forEach((p, i) => { const k = p[0].toFixed(9) + ',' + p[1].toFixed(9) + ',' + y[i]; if (seen.has(k)) dup++; else seen.add(k); });
    if (dup) notes.push(`${dup} point${dup === 1 ? ' repeats' : 's repeat'} another point exactly (rounded measurements), so fewer dots are visible than rows.`);
    const rowsUsed = idx.map(i => S[i]);
    return { X, y, rows: rowsUsed, classes: keep, counts: keep.map((_, c) => y.filter(v => v === c).length), axes, scale, pca, full: fullOf(t, cols, rowsUsed, [lab.i]), report: { rows: t.rows.length, usable: from, used: X.length }, notes };
  }
  // every number column (except those in skip) of the rows used, standardized; a column missing a value in a used row is left out
  function fullOf(t, cols, rows, skip) {
    const use = cols.filter(c => c.numeric && !skip.includes(c.i) && rows.every(r => isNum(t.rows[r][c.i])));
    const Z = rows.map(r => use.map(c => +t.rows[r][c.i])), names = [];
    const keepJ = [];
    use.forEach((c, j) => {
      const m = Z.reduce((s, r) => s + r[j], 0) / Z.length, sd = Math.sqrt(Z.reduce((s, r) => s + (r[j] - m) ** 2, 0) / Z.length);
      if (sd > 1e-12) { Z.forEach(r => (r[j] = (r[j] - m) / sd)); keepJ.push(j); names.push(c.name); }
    });
    return { Z: Z.map(r => keepJ.map(j => r[j])), names };
  }

  /* regression: the target is the vertical axis; the horizontal axis is one number column or the first principal
     component of the other number columns. X = [[x, target]] in the box, y = 0 for every row. */
  function buildTarget(t, spec) {
    const cols = describe(t), notes = [], maxRows = spec.maxRows || 300;
    const tg = cols[spec.label];
    if (!tg) return { error: 'Choose the column that holds the number to predict.' };
    if (!tg.numeric) return { error: `“${tg.name}” holds text, not numbers, so it cannot be predicted by regression.` };
    const usePca = spec.x === 'pca';
    const feats = usePca ? cols.filter(c => c.numeric && c.i !== tg.i).map(c => c.i) : [spec.x];
    if (!usePca) {
      const c = cols[spec.x];
      if (!c) return { error: 'Choose the column for the horizontal axis.' };
      if (!c.numeric) return { error: `“${c.name}” holds text, not numbers, so it cannot be an axis.` };
      if (c.i === tg.i) return { error: `“${c.name}” is the target; choose another column for the horizontal axis.` };
    } else if (feats.length < 2) return { error: 'A principal component needs at least two number columns besides the target.' };
    let bad = 0; const R = [], T = [], S = [];
    t.rows.forEach((r, ri) => {
      const v = r[tg.i], z = feats.map(j => (isNum(r[j]) ? +r[j] : NaN));
      if (!isNum(v) || z.some(Number.isNaN)) { bad++; return; }
      R.push(z); T.push(+v); S.push(ri);
    });
    if (bad) notes.push(`${bad} row${bad === 1 ? '' : 's'} with a missing or non-numeric value ${bad === 1 ? 'was' : 'were'} skipped.`);
    if (R.length < 3) return { error: 'Fewer than 3 usable rows: regression needs more points.' };
    let idx = R.map((_, i) => i); const from = idx.length;
    if (from > maxRows) {
      const rnd = M.rng(spec.seed || 1);
      for (let i = idx.length - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [idx[i], idx[j]] = [idx[j], idx[i]]; }
      idx = idx.slice(0, maxRows).sort((a, b) => a - b);
      notes.push(`The table has ${from} usable rows; a random ${idx.length} of them are shown, so every model can refit while you drag.`);
    }
    let xs, xname, pca = null;
    if (usePca) {
      const Z = idx.map(i => R[i]);
      const sd0 = feats.map((_, j) => { const m = Z.reduce((s, r) => s + r[j], 0) / Z.length; return Math.sqrt(Z.reduce((s, r) => s + (r[j] - m) ** 2, 0) / Z.length); });
      const live = feats.map((_, j) => j).filter(j => sd0[j] > 1e-12);
      if (live.length < 2) return { error: 'A principal component needs at least two number columns that vary.' };
      pca = pca2(Z.map(r => live.map(j => r[j])), live.map(j => cols[feats[j]].name));
      xs = pca.scores.map(r => r[0]); xname = `PC1 of the other columns (${(100 * pca.explained[0]).toFixed(0)}% of their variance)`;
    } else { xs = idx.map(i => R[i][0]); xname = cols[spec.x].name; }
    const ts = idx.map(i => T[i]);
    const axis = (v, name) => { const lo = Math.min(...v), hi = Math.max(...v); if (!(hi - lo > 1e-12)) return null; const a = 1.8 / (hi - lo); return { name, a, b: -a * (lo + hi) / 2, lo, hi }; };
    const ax = axis(xs, xname), at = axis(ts, tg.name);
    if (!ax) return { error: `“${xname}” has the same value in every row, so the points would sit on a vertical line.` };
    if (!at) return { error: `“${tg.name}” has the same value in every row: there is nothing to predict.` };
    const X = xs.map((v, i) => [ax.a * v + ax.b, at.a * ts[i] + at.b]);
    const rowsUsed = idx.map(i => S[i]);
    return { X, y: X.map(() => 0), rows: rowsUsed, classes: [], counts: [], target: true, axes: [ax, at], scale: 'each', pca, full: fullOf(t, cols, rowsUsed, [tg.i]), report: { rows: t.rows.length, usable: from, used: X.length }, notes };
  }
  // from the box back to the column's own units
  const unscale = (ax, s) => (s - ax.b) / ax.a;

  /* ---------- writing ---------- */
  const q = s => { s = String(s); return /[",\n\r]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s; };
  const toCSV = (header, rows) => [header].concat(rows).map(r => r.map(q).join(',')).join('\n') + '\n';

  return { parse, describe, guess, build, unscale, toCSV, isNum, isMissing, sniff, pca2 };
});
