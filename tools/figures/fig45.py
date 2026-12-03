"""Section 4.5 figures (Chapter 1 layout). The Supervised ML deck has no cross-validation slides; the pictures come from
the Deep Learning 2 deck (slides 131-137) and are recreated and extended here: the three-way split, one validation
split as a noisy measurement, k-fold with the real fold errors, four variants, choosing k, the tuning workflow, grid
search as a table, nested cross-validation, ordered splits for time series, and mean and spread with the one-SE rule.
Every number is computed here from the data of the section's own Python cells (sin(2 pi x) + noise 0.3, rng seed 3,
n = 40, folds from permutation seed 0).
    cd tools/figures && uv run --no-project --python 3.12 --with numpy==1.26.4 python fig45.py
Writes fig45.json and prints the numbers quoted in the section text."""
import json, math
import numpy as np
from svgkit import f, arrow, text, tex as M
out, nums = {}, {}
TR, VA, TE = 'p-teal', 'p-gold', 'p-rose'          # training, validation, test: one role, one color, in every figure
POS, NEG = 'p-blue', 'p-rose'                      # class colors (as in 4.4)

def fo(x, y, w, h, content, fs=14, cls='ink', align='center'):
    return (f'<foreignObject x="{f(x)}" y="{f(y)}" width="{f(w)}" height="{f(h)}"><div xmlns="http://www.w3.org/1999/xhtml" class="fo {cls}" '
            f'style="font-size:{fs}px;text-align:{align};height:100%;display:flex;flex-direction:column;justify-content:center;line-height:1.25"><div style="white-space:normal">{content}</div></div></foreignObject>')
def poly(pts): return 'M' + ' L'.join(f'{f(a)},{f(b)}' for a, b in pts)
def blk(x, y, w, h, col, label='', fs=12, sw=1.4, op=None, bold=False, rx=4):
    o = f';fill-opacity:{op}' if op is not None else ''
    s = f'<g class="{col}"><rect class="pf" x="{f(x)}" y="{f(y)}" width="{f(w)}" height="{f(h)}" rx="{rx}" style="stroke-width:{sw}{o}"/>'
    if label:
        s += text(x + w / 2, y + h / 2 + fs * 0.36, label, 'pt', 'middle', f' style="font-size:{fs}px;font-weight:{700 if bold else 600}"')
    return s + '</g>'
def unused(x, y, w, h):
    return f'<rect x="{f(x)}" y="{f(y)}" width="{f(w)}" height="{f(h)}" rx="4" style="fill:none;stroke:var(--line);stroke-width:1.4;stroke-dasharray:4 4"/>'
LOCK = '<rect x="5" y="11" width="14" height="9" rx="2"/><path d="M8 11V8a4 4 0 0 1 8 0v3"/>'
def lock(x, y, s=16, col=TE):
    return f'<g class="{col}"><svg x="{f(x)}" y="{f(y)}" width="{s}" height="{s}" viewBox="0 0 24 24"><g class="ps" style="fill:none;stroke-width:2.2;stroke-linecap:round">{LOCK}</g></svg></g>'
def num(x, y, k, col='p-slate'):
    return f'<g class="{col}"><circle class="pd" cx="{f(x)}" cy="{f(y)}" r="11"/></g>' + text(x, y + 4.5, str(k), '', 'middle', ' style="font:700 13px var(--sans);fill:var(--surface)"')
def key(x, y, col, s, dash=False):
    r = unused(x, y - 10, 22, 13) if dash else blk(x, y - 10, 22, 13, col, rx=3)
    return r + text(x + 28, y + 1, s, 'sm', 'start')

# ---------------- the section's data (exactly as in the Python cells) ----------------
ftrue = lambda x: np.sin(2 * np.pi * x)
rng = np.random.default_rng(3); n = 40
x = (np.arange(n) + rng.uniform(size=n)) / n
y = ftrue(x) + 0.3 * rng.normal(size=n)
x_test = rng.uniform(size=5000); y_test = ftrue(x_test) + 0.3 * rng.normal(size=5000)
def design(xs, d): return np.vander(2 * xs - 1, d + 1, increasing=True)
def fit(xs, ys, d): return np.linalg.lstsq(design(xs, d), ys, rcond=None)[0]
def mse(w, xs, ys): return float(np.mean((design(xs, len(w) - 1) @ w - ys) ** 2))
def kfold(nn, k, seed): return np.array_split(np.random.default_rng(seed).permutation(nn), k)
def fold_errors(k, seed, d=3):
    fo_ = kfold(n, k, seed)
    return np.array([mse(fit(np.delete(x, fo_[i]), np.delete(y, fo_[i]), d), x[fo_[i]], y[fo_[i]]) for i in range(k)])

E = fold_errors(5, 0)
CV, SD = E.mean(), E.std(ddof=1)
SE = SD / math.sqrt(5)
DEG = list(range(11))
TAB = np.array([fold_errors(5, 0, d) for d in DEG])
CVd, SEd = TAB.mean(1), TAB.std(1, ddof=1) / math.sqrt(5)
TRd = np.array([mse(fit(x, y, d), x, y) for d in DEG])
best = int(np.argmin(CVd)); TEST = mse(fit(x, y, best), x_test, y_test)
one_se = [d for d in DEG if CVd[d] <= CVd[best] + SEd[best]]
assert np.allclose(np.round(E, 4), [0.0731, 0.1210, 0.0858, 0.0836, 0.1369]) and round(CV, 4) == 0.1001 and round(SD, 4) == 0.0274
assert best == 3 and round(TEST, 4) == 0.1033 and round(TRd[0], 4) == 0.6635 and round(TRd[10], 4) == 0.0741
nums['folds'] = dict(E=np.round(E, 4).tolist(), cv=round(CV, 4), sd=round(SD, 4), se=round(SE, 4), test=round(TEST, 4))
nums['degrees'] = dict(cv=np.round(CVd, 4).tolist(), se=np.round(SEd, 4).tolist(), train=np.round(TRd, 4).tolist(), best=best, one_se=one_se, thr=round(CVd[best] + SEd[best], 4))

# ---- A. three sets (Deep Learning 2, slide 131) ----
SPL = [('training', 0.70, TR), ('validation', 0.15, VA), ('test', 0.15, TE)]
X0, WB, YB = 30, 580, 44
g = ['<svg class="fig big" viewBox="0 0 640 262" role="img" aria-label="The labeled data split into three parts: 70 percent training, 15 percent validation and 15 percent test. Training fits the weights, validation chooses hyperparameters and compares models, the test set gives the final grade and is used once.">']
g.append(text(320, 18, 'all labeled examples', 'sm', 'middle', ' style="font-weight:700"'))
xs_, segs = X0, []
for name, frac, col in SPL:
    w = frac * WB; segs.append((xs_, w))
    g.append(blk(xs_ + 1, YB, w - 2, 42, col, name, 15, 1.8, bold=True))
    g.append(text(xs_ + w / 2, YB - 6, f'{round(frac * 100)}%', 'sm', 'middle', ' style="font-family:var(--mono);font-weight:700"'))
    xs_ += w
g.append(lock(segs[2][0] + segs[2][1] - 22, YB + 4, 15))
ROLE = [('Training set', ['fits the weights w', 'seen at every step']),
        ('Validation set', ['chooses hyperparameters', 'and compares models']),
        ('Test set', ['gives the final grade', 'used once, at the end'])]
for k, ((title, lines), (sx, sw)) in enumerate(zip(ROLE, segs)):
    cx = 22 + 206 * k
    col = SPL[k][2]
    s = ['<g class="f">', f'<g class="{col}"><line class="ps" x1="{f(sx + sw / 2)}" y1="{YB + 44}" x2="{f(cx + 97)}" y2="122" style="stroke-width:1.6"/></g>',
         f'<g class="{col}"><rect class="pf" x="{cx}" y="122" width="194" height="92" rx="12" style="stroke-width:1.6"/>' + text(cx + 14, 148, title, 'pt h', 'start', ' style="font-size:15px"') + '</g>']
    for j, ln in enumerate(lines): s.append(text(cx + 14, 174 + 20 * j, ln, 'sm', 'start'))
    s.append('</g>'); g.append(''.join(s))
g.append('<g class="f">' + text(320, 248, 'One split: every score depends on which examples happened to land in which part.', 'sm', 'middle', ' style="font-weight:700"') + '</g>')
g.append('</svg>'); out['holdout'] = ''.join(g)

# ---- B. one split is a noisy measurement ----
p0, m0 = 0.9, 100
pmf = {j: math.comb(m0, j) * p0 ** j * (1 - p0) ** (m0 - j) for j in range(m0 + 1)}
band = sum(pmf[j] for j in range(84, 97))
sdm = {m: math.sqrt(p0 * (1 - p0) / m) for m in [100, 400, 1000, 10000]}
nums['noisy'] = dict(band=round(band, 4), sd={m: round(v, 4) for m, v in sdm.items()})
assert abs(sdm[100] - 0.03) < 1e-12
LX0, LX1, LY0, LY1 = 44, 324, 40, 214
J0, J1 = 76, 100
bw = (LX1 - LX0) / (J1 - J0 + 1); pmax = max(pmf.values())
g = ['<svg class="fig big" viewBox="0 0 640 286" role="img" aria-label="Left: the measured accuracy of a model that is truly 90 percent accurate, on 100 validation examples, as a bar chart of probabilities. 97 percent of validation sets give a value between 84 and 96 percent. Right: the range of plus or minus two standard deviations for 100, 400, 1000 and 10,000 validation examples: 6, 3, 1.9 and 0.6 points.">']
g.append(text(LX0, 22, f'Truly 90% accurate, scored on m = {m0}', 'h', 'start', ' style="font-size:14px"'))
for j in range(J0, J1 + 1):
    h = pmf[j] / pmax * (LY1 - LY0 - 14); xx = LX0 + (j - J0) * bw
    col = TR if 84 <= j <= 96 else 'p-slate'
    g.append(f'<g class="{col}"><rect class="pd" x="{f(xx + 1)}" y="{f(LY1 - h)}" width="{f(bw - 2)}" height="{f(h)}" rx="1.5" style="opacity:{0.85 if col == TR else 0.4}"/></g>')
g.append(f'<line class="axis" x1="{LX0}" y1="{LY1}" x2="{LX1}" y2="{LY1}"/>')
for j in [76, 80, 84, 88, 92, 96, 100]:
    g.append(text(LX0 + (j - J0 + 0.5) * bw, LY1 + 16, f'{j}%', 'sm', 'middle'))
g.append(text((LX0 + LX1) / 2, LY1 + 36, 'measured validation accuracy', 'sm', 'middle'))
xt = LX0 + (90 - J0 + 0.5) * bw
g.append(f'<g class="p-slate"><line class="ps" x1="{f(xt)}" y1="{LY0 + 4}" x2="{f(xt)}" y2="{LY1}" style="stroke-dasharray:5 4;stroke-width:1.6"/></g>')
g.append(text(xt + 6, LY0 + 14, 'true 90%', 'sm', 'start', ' style="font-weight:700"'))
g.append(f'<g class="{TR}">' + text(LX0 + 2, LY0 + 48, f'{round(band * 100)}% of the time', 'pt sm', 'start', ' style="font-weight:700"')
         + text(LX0 + 2, LY0 + 64, 'between 84% and 96%', 'pt sm', 'start', ' style="font-weight:700"') + '</g>')
g.append('<g class="f">')
for v, lab, dy in [(89, '89%', 0), (91, '91%', 0)]:
    xv = LX0 + (v - J0 + 0.5) * bw
    g.append(f'<g class="p-purple"><path class="pd" d="M{f(xv)},{LY1 + 44} l-6,10 h12 z"/></g>')
g.append(f'<g class="p-purple">' + text(LX0 + (90 - J0 + 0.5) * bw, LY1 + 68, 'two models, 2 points apart: no ranking possible', 'pt sm', 'middle', ' style="font-weight:700"') + '</g></g>')
RX0, RX1 = 404, 624
ax = lambda a: RX0 + (a - 0.84) / 0.12 * (RX1 - RX0)
g.append('<g class="f">' + text(RX0 - 40, 22, 'Larger m, narrower range', 'h', 'start', ' style="font-size:14px"'))
for k, (m, sdv) in enumerate(sdm.items()):
    yy = 64 + 38 * k
    g.append(text(RX0 - 12, yy + 5, f'm = {m:,}', 'sm', 'end', ' style="font-family:var(--mono)"'))
    g.append(f'<line x1="{RX0}" y1="{yy}" x2="{RX1}" y2="{yy}" style="stroke:var(--line)"/>')
    g.append(f'<g class="{TR}"><rect class="pd" x="{f(ax(p0 - 2 * sdv))}" y="{yy - 6}" width="{f(ax(p0 + 2 * sdv) - ax(p0 - 2 * sdv))}" height="12" rx="6" style="opacity:.8"/></g>')
    g.append(f'<circle cx="{f(ax(p0))}" cy="{yy}" r="3" style="fill:var(--ink)"/>')
    g.append(text(RX1, yy - 10, f'± {200 * sdv:.1f} pts', 'sm', 'end', ' style="font-family:var(--mono)"'))
for a in [0.84, 0.90, 0.96]:
    g.append(text(ax(a), 64 + 38 * 4 + 2, f'{round(a * 100)}%', 'sm', 'middle'))
g.append(text((RX0 + RX1) / 2, 64 + 38 * 4 + 22, 'bar: ± 2 standard deviations', 'sm', 'middle'))
g.append(text((RX0 + RX1) / 2, 64 + 38 * 4 + 44, '…but every extra validation example', 'sm', 'middle', ' style="font-style:italic"'))
g.append(text((RX0 + RX1) / 2, 64 + 38 * 4 + 60, 'is one fewer training example.', 'sm', 'middle', ' style="font-style:italic"') + '</g>')
g.append('</svg>'); out['noisy'] = ''.join(g)

# ---- C. k-fold (Deep Learning 2, slide 132, top) with the real fold errors ----
BX, BWID, BG, RY, RH, RS = 84, 66, 4, 44, 28, 38
g = ['<svg class="fig big" viewBox="0 0 640 296" role="img" aria-label="Five-fold cross-validation on the 40 points. Each round validates on a different fold and trains on the other four. The five validation errors are 0.073, 0.121, 0.086, 0.084 and 0.137; their average, the cross-validated error, is 0.100.">']
for j in range(5):
    g.append(text(BX + j * (BWID + BG) + BWID / 2, 32, f'fold {j + 1}', 'sm', 'middle', ' style="font-weight:700"'))
g.append(text(560, 32, 'validation error', 'sm', 'middle', ' style="font-weight:700"'))
EMX = 0.14
for i in range(5):
    yy = RY + RS * i
    s = [f'<g{"" if i == 0 else " class=" + chr(34) + "f" + chr(34)}>', text(BX - 12, yy + RH / 2 + 4, f'round {i + 1}', 'sm', 'end')]
    for j in range(5):
        xx = BX + j * (BWID + BG)
        s.append(blk(xx, yy, BWID, RH, VA if i == j else TR, 'validate' if i == j else 'train', 12, 2 if i == j else 1.2, bold=(i == j), op=None if i == j else 0.55))
    s.append('<g class="p-slate">' + arrow(BX + 5 * (BWID + BG) + 2, yy + RH / 2, 448, yy + RH / 2, 'ps', 1.6, 8) + '</g>')
    s.append(M(456, yy + RH / 2 + 2, rf'\(E_{i + 1}\)', 'ink', 'start', 15))
    s.append(f'<rect x="488" y="{yy + 7}" width="{f(EMX / EMX * 100)}" height="14" rx="3" style="fill:var(--sunk);stroke:var(--line)"/>'
             f'<g class="{VA}"><rect class="pd" x="488" y="{yy + 7}" width="{f(E[i] / EMX * 100)}" height="14" rx="3"/></g>'
             + text(596, yy + 19, f'{E[i]:.3f}', 'sm', 'start', ' style="font-family:var(--mono);font-weight:700"'))
    s.append('</g>'); g.append(''.join(s))
g.append('<g class="f">' + M(320, 252, rf'cross-validated error \(\mathrm{{CV}} = \tfrac{{1}}{{5}}\,(E_1 + E_2 + E_3 + E_4 + E_5) = {CV:.3f}\)', 'ink', 'middle', 17) + '</g>')
g.append(key(84, 288, TR, 'train (4 folds, 32 points)') + key(300, 288, VA, 'validate (1 fold, 8 points)'))
g.append('</svg>'); out['kfold'] = ''.join(g)

# ---- D. four variants (Deep Learning 2, slides 133 and 137) ----
# stratified: 20 examples, 4 positives. Find a plain shuffle that leaves one fold without a positive.
lab = np.array([1] * 4 + [0] * 16)
for seed in range(100):
    fl = kfold(20, 5, seed)
    cnt = [int(lab[ff].sum()) for ff in fl]
    if 0 in cnt and max(cnt) >= 2: break
nums['strat'] = dict(seed=seed, plain=cnt)
plain = [sorted(lab[ff].tolist(), reverse=True) for ff in fl]
strat = [[1, 0, 0, 0] for _ in range(5)]
g = ['<svg class="fig big" viewBox="0 0 640 346" role="img" aria-label="Four variants of k-fold cross-validation. Stratified: a plain shuffle of 20 examples with 4 positives can leave a fold with no positive; stratified folds each get one. Leave-one-out: n rounds, each validating on one example. Repeated: a new shuffle each time, so the validation fold of round 1 is a different set of examples. Group: all rows of one patient stay in the same fold.">']
PW, PH = 306, 160
def panel(px, py, col, title, sub):
    return (f'<g class="{col}"><rect class="pf" x="{px}" y="{py}" width="{PW}" height="{PH}" rx="12" style="stroke-width:1.4;fill-opacity:.35"/>'
            + text(px + 12, py + 22, title, 'pt h', 'start', ' style="font-size:15px"') + '</g>' + text(px + 12, py + PH - 10, sub, 'sm', 'start'))
# (a) stratified
px, py = 8, 8
s = ['<g class="f">', panel(px, py, 'p-blue', 'Stratified', 'every fold gets its share of the rare class')]
for r, (rowlab, folds_) in enumerate([('shuffled', plain), ('stratified', strat)]):
    yy = py + 46 + 44 * r
    s.append(text(px + 76, yy + 15, rowlab, 'sm', 'end'))
    for j, fl_ in enumerate(folds_):
        xx = px + 84 + j * 43
        s.append(f'<rect x="{xx}" y="{yy}" width="39" height="24" rx="4" style="fill:var(--surface);stroke:var(--line)"/>')
        for q, c in enumerate(fl_):
            s.append(f'<g class="{POS if c else NEG}"><circle class="pd" cx="{xx + 6 + q * 9}" cy="{yy + 12}" r="3.6"/></g>')
    bad = [j for j, fl_ in enumerate(folds_) if sum(fl_) == 0]
    for j in bad:
        s.append(f'<g class="p-orange"><rect class="ps" x="{px + 82 + j * 43}" y="{yy - 2}" width="43" height="28" rx="5" style="fill:none;stroke-width:2"/></g>')
s.append(f'<g class="p-orange">' + text(px + 84, py + 130, 'orange: a fold with no positive', 'pt sm', 'start', ' style="font-weight:700;font-size:11px"') + '</g>')
s.append('</g>'); g.append(''.join(s))
# (b) leave-one-out
px, py = 326, 8
s = ['<g class="f">', panel(px, py, 'p-purple', 'Leave-one-out (k = n)', 'n rounds, each validates on one example')]
NL = 8
for r in range(NL):
    yy = py + 34 + 12.5 * r
    for j in range(NL):
        s.append(f'<g class="{VA if j == r else TR}"><rect class="pd" x="{px + 20 + j * 22}" y="{f(yy)}" width="20" height="9.5" rx="2" style="opacity:{1 if j == r else 0.45}"/></g>')
s.append(text(px + 208, py + 66, f'{NL} examples:', 'sm', 'start') + text(px + 208, py + 84, f'{NL} fits', 'sm', 'start', ' style="font-weight:700"'))
s.append('</g>'); g.append(''.join(s))
# (c) repeated
px, py = 8, 180
s = ['<g class="f">', panel(px, py, 'p-green', 'Repeated k-fold', 'reshuffle, run k-fold again, average all scores')]
NR = 15
for r in range(3):
    yy = py + 38 + 24 * r
    fl = kfold(NR, 5, 10 + r)
    s.append(text(px + 76, yy + 13, f'repeat {r + 1}', 'sm', 'end'))
    for j in range(NR):
        inval = j in fl[0]
        s.append(f'<g class="{VA if inval else TR}"><rect class="pd" x="{px + 84 + j * 14}" y="{yy}" width="12" height="17" rx="2" style="opacity:{1 if inval else 0.45}"/></g>')
s.append(text(px + 84, py + 122, 'gold: the round-1 fold, a new set each time', 'sm', 'start', ' style="font-size:11px"'))
s.append('</g>'); g.append(''.join(s))
# (d) group
px, py = 326, 180
s = ['<g class="f">', panel(px, py, 'p-orange', 'Group k-fold', 'all rows of one patient stay in one fold')]
GR = ['A'] * 3 + ['B'] * 2 + ['C'] * 4 + ['D'] * 2 + ['E'] * 3
GF = {'A': 0, 'B': 0, 'C': 1, 'D': 2, 'E': 2}
for r in range(3):
    yy = py + 38 + 24 * r
    s.append(text(px + 70, yy + 13, f'round {r + 1}', 'sm', 'end'))
    for j, gname in enumerate(GR):
        inval = GF[gname] == r
        s.append(f'<g class="{VA if inval else TR}"><rect class="pd" x="{px + 78 + j * 15}" y="{yy}" width="13" height="17" rx="2" style="opacity:{1 if inval else 0.45}"/></g>')
        s.append(text(px + 84.5 + j * 15, yy + 13, gname, '', 'middle', ' style="font:700 10px var(--mono);fill:var(--ink)"'))
s.append(text(px + 78, py + 122, 'letters: patients A to E', 'sm', 'start', ' style="font-size:11px"'))
s.append('</g>'); g.append(''.join(s))
g.append('</svg>'); out['variants'] = ''.join(g)

# ---- E. choosing k: cost, training share, and the estimate over 100 reshuffles ----
KS = [2, 4, 5, 8, 10, 20, 40]
CK = {k: np.array([fold_errors(k, sd).mean() for sd in range(100)]) for k in KS}
nums['choosek'] = {k: dict(mean=round(float(v.mean()), 4), sd=round(float(v.std()), 4)) for k, v in CK.items()}
assert CK[40].std() < 1e-12
g = ['<svg class="fig big" viewBox="0 0 640 300" role="img" aria-label="Left: with k folds each round trains on (k minus 1) over k of the data and k models are fitted: 50 percent and 2 fits for k equals 2, 80 percent and 5 fits for 5, 90 percent and 10 fits for 10, 97.5 percent and 40 fits for leave-one-out. Right: the cross-validated error over 100 reshuffles for k from 2 to 40, mean and spread. Small k is higher and more spread out; leave-one-out has no spread. All lie above the test error of the model fitted on all 40 points, 0.103.">']
g.append(text(16, 22, 'Each round trains on', 'h', 'start', ' style="font-size:14px"') + text(266, 22, 'fits', 'h', 'end', ' style="font-size:14px"'))
for r, k in enumerate([2, 5, 10, 40]):
    yy = 44 + 50 * r; frac = (k - 1) / k
    s = [f'<g{"" if r == 0 else " class=" + chr(34) + "f" + chr(34)}>']
    s.append(text(16, yy + 16, 'k = n = 40' if k == 40 else f'k = {k}', 'sm', 'start', ' style="font-weight:700"'))
    s.append(blk(96, yy + 2, 130 * frac, 20, TR, rx=3) + blk(96 + 130 * frac, yy + 2, 130 * (1 - frac), 20, VA, rx=3))
    s.append(text(96, yy + 38, f'{frac * 100:g}% of the data', 'sm', 'start'))
    s.append(text(266, yy + 17, str(k), 'sm', 'end', ' style="font:700 15px var(--mono)"'))
    s.append('</g>'); g.append(''.join(s))
PX0, PX1, PY0, PY1 = 352, 624, 40, 224
YL, YH = 0.08, 0.16
py_ = lambda v: PY1 - (v - YL) / (YH - YL) * (PY1 - PY0)
px_ = lambda i: PX0 + 16 + i * (PX1 - PX0 - 32) / (len(KS) - 1)
g.append('<g class="f">' + text(PX0 - 40, 22, 'The estimate, over 100 reshuffles', 'h', 'start', ' style="font-size:14px"'))
g.append(f'<line class="axis" x1="{PX0}" y1="{PY1}" x2="{PX1}" y2="{PY1}"/><line class="axis" x1="{PX0}" y1="{PY0}" x2="{PX0}" y2="{PY1}"/>')
for v in [0.08, 0.10, 0.12, 0.14, 0.16]:
    g.append(text(PX0 - 6, py_(v) + 4, f'{v:.2f}', 'sm', 'end'))
g.append(f'<g class="{TE}"><line class="ps" x1="{PX0}" y1="{f(py_(TEST))}" x2="{PX1}" y2="{f(py_(TEST))}" style="stroke-dasharray:6 4;stroke-width:1.8"/>'
         + text(PX1, py_(TEST) + 16, f'test error of the final model {TEST:.3f}', 'pt sm', 'end', ' style="font-weight:700"') + '</g>')
for i, k in enumerate(KS):
    mu, sd = CK[k].mean(), CK[k].std()
    xx = px_(i)
    g.append(f'<g class="p-blue"><line class="ps" x1="{f(xx)}" y1="{f(py_(mu - sd))}" x2="{f(xx)}" y2="{f(py_(mu + sd))}" style="stroke-width:2.4"/>'
             f'<circle class="pd" cx="{f(xx)}" cy="{f(py_(mu))}" r="5"/></g>')
    g.append(text(xx, PY1 + 16, 'n' if k == 40 else str(k), 'sm', 'middle', ' style="font-family:var(--mono)"'))
g.append(text((PX0 + PX1) / 2, PY1 + 34, 'number of folds k', 'sm', 'middle'))
g.append(f'<g class="p-blue">' + text(px_(0) + 10, py_(CK[2].mean() + CK[2].std()) - 4, 'dot: mean · bar: ± 1 standard deviation', 'pt sm', 'start', ' style="font-weight:700"') + '</g>')
g.append('</g>')
g.append('<g class="f">' + text(320, 292, 'Small k: pessimistic and jumpy. Large k: steady but k fits. Five or ten is the usual compromise.', 'sm', 'middle', ' style="font-weight:700"') + '</g>')
g.append('</svg>'); out['choosek'] = ''.join(g)

# ---- F. the tuning workflow (Deep Learning 2, slide 132 bottom, and slide 135) ----
g = ['<svg class="fig big" viewBox="0 0 640 300" role="img" aria-label="The workflow for choosing a hyperparameter. One: split off the test set and lock it. Two: list candidate values, here polynomial degrees 0 to 10. Three: cross-validate every candidate on the same five folds. Four: keep the best, degree 3. Five: refit it on all the training data and measure it once on the test set, 0.103.">']
g.append(num(16, 34, 1) + text(34, 39, 'Set the test set aside', 'h', 'start', ' style="font-size:14px"'))
g.append(blk(220, 18, 300, 34, TR, 'training data (85%)', 13, 1.6, bold=True) + blk(522, 18, 98, 34, TE, 'test (15%)', 13, 1.6, bold=True) + lock(600, 38, 13))
g.append('<g class="f">' + num(16, 92, 2) + text(34, 97, 'List the candidates', 'h', 'start', ' style="font-size:14px"'))
for d in DEG:
    g.append(f'<g class="p-purple"><rect class="pf" x="{34 + d * 17}" y="110" width="15" height="20" rx="3" style="stroke-width:1.2"/></g>' + text(41.5 + d * 17, 124, str(d), '', 'middle', ' style="font:600 10px var(--mono);fill:var(--ink)"'))
g.append(text(34, 146, 'polynomial degree d = 0 … 10', 'sm', 'start') + '</g>')
g.append('<g class="f">' + num(240, 92, 3) + text(258, 97, 'Cross-validate each, same folds', 'h', 'start', ' style="font-size:14px"'))
for stack in range(3, -1, -1):
    ox, oy = 262 + stack * 8, 108 + stack * 6
    if stack:
        g.append(f'<rect x="{ox}" y="{oy}" width="{5 * 22}" height="{5 * 12}" rx="3" style="fill:var(--surface);stroke:var(--line)"/>')
    else:
        for i in range(5):
            for j in range(5):
                g.append(f'<g class="{VA if i == j else TR}"><rect class="pd" x="{ox + j * 22}" y="{oy + i * 12}" width="20" height="10" rx="2" style="opacity:{1 if i == j else 0.45}"/></g>')
g.append(text(400, 132, '× 11 candidates', 'sm', 'start', ' style="font-weight:700"') + text(400, 150, '= 55 fits', 'sm', 'start') + '</g>')
g.append('<g class="f">' + num(16, 202, 4) + text(34, 207, 'Keep the lowest CV error', 'h', 'start', ' style="font-size:14px"'))
g.append(blk(34, 222, 170, 34, 'p-green', f'd = {best} · CV {CVd[best]:.3f}', 13, 1.8, bold=True) + '</g>')
g.append('<g class="f">' + num(240, 202, 5) + text(258, 207, 'Refit on all training data, test once', 'h', 'start', ' style="font-size:14px"'))
g.append(blk(258, 222, 150, 34, TR, f'refit d = {best}', 13, 1.6, bold=True) + '<g class="p-slate">' + arrow(412, 239, 444, 239, 'ps', 1.8, 8) + '</g>'
         + blk(448, 222, 172, 34, TE, f'test error {TEST:.3f}', 13, 1.8, bold=True))
g.append(text(258, 280, 'Report this number. Do not go back and tune again.', 'sm', 'start', ' style="font-weight:700"') + '</g>')
g.append('</svg>'); out['workflow'] = ''.join(g)

# ---- G. grid search as a table (fold errors for every degree) ----
GX, GY, RHT = 64, 48, 22
CW = 64
COLX = {'f': [GX + 50 + j * CW for j in range(5)], 'cv': GX + 50 + 5 * CW + 14, 'tr': GX + 50 + 5 * CW + 14 + 82}
lg = lambda v: (math.log10(v) - math.log10(0.07)) / (math.log10(0.95) - math.log10(0.07))
g = ['<svg class="fig big" viewBox="50 0 720 310" role="img" aria-label="A table with one row per polynomial degree from 0 to 10 and one column per fold, holding the validation errors. The cross-validation column is the row average; it is lowest, 0.100, at degree 3. The training-error column falls all the way to degree 10 and would pick the most complex model.">']
g.append(text(GX + 20, GY - 12, 'degree', 'sm', 'middle', ' style="font-weight:700"'))
for j in range(5): g.append(text(COLX['f'][j] + CW / 2 - 2, GY - 12, f'fold {j + 1}', 'sm', 'middle', ' style="font-weight:700"'))
g.append('<g class="f">' + text(COLX['cv'] + 34, GY - 12, 'CV (mean)', 'sm', 'middle', ' style="font-weight:700"'))
for d in DEG:
    yy = GY + d * RHT
    g.append(f'<g class="p-blue"><rect class="pd" x="{COLX["cv"]}" y="{yy + 1}" width="68" height="{RHT - 2}" rx="3" style="opacity:{f(0.12 + 0.5 * lg(CVd[d]))}"/></g>'
             + text(COLX['cv'] + 34, yy + 15, f'{CVd[d]:.3f}', 'sm', 'middle', ' style="font-family:var(--mono);font-weight:700"'))
g.append('</g>')
for d in DEG:
    yy = GY + d * RHT
    g.append(text(GX + 20, yy + 15, str(d), 'sm', 'middle', ' style="font-family:var(--mono);font-weight:700"'))
    for j in range(5):
        v = TAB[d, j]
        g.append(f'<g class="{VA}"><rect class="pd" x="{COLX["f"][j]}" y="{yy + 1}" width="{CW - 4}" height="{RHT - 2}" rx="3" style="opacity:{f(0.1 + 0.6 * lg(v))}"/></g>'
                 + text(COLX['f'][j] + (CW - 4) / 2, yy + 15, f'{v:.3f}', 'sm', 'middle', ' style="font-family:var(--mono)"'))
yb = GY + best * RHT
g.append(f'<g class="f"><g class="p-green"><rect class="ps" x="{GX - 2}" y="{yb - 1}" width="{COLX["cv"] + 70 - GX + 4}" height="{RHT + 2}" rx="5" style="fill:none;stroke-width:2.6"/>'
         + text(COLX['tr'] + 82, yb + 15, f'← lowest CV: d = {best}', 'pt sm', 'start', ' style="font-weight:700"') + '</g></g>')
g.append('<g class="f">' + text(COLX['tr'] + 34, GY - 12, 'training', 'sm', 'middle', ' style="font-weight:700"'))
for d in DEG:
    yy = GY + d * RHT
    g.append(f'<g class="{TE}"><rect class="pd" x="{COLX["tr"]}" y="{yy + 1}" width="68" height="{RHT - 2}" rx="3" style="opacity:{f(0.12 + 0.5 * lg(TRd[d]))}"/></g>'
             + text(COLX['tr'] + 34, yy + 15, f'{TRd[d]:.3f}', 'sm', 'middle', ' style="font-family:var(--mono)"'))
y10 = GY + 10 * RHT
g.append(f'<g class="{TE}">' + text(COLX['tr'] + 82, y10 + 15, '← lowest training error:', 'pt sm', 'start', ' style="font-weight:700"')
         + text(COLX['tr'] + 82, y10 + 31, '   d = 10, the most complex', 'pt sm', 'start', ' style="font-weight:700"') + '</g></g>')
g.append('</svg>'); out['gridtab'] = ''.join(g)

# ---- H. nested cross-validation ----
g = ['<svg class="fig big" viewBox="0 0 640 300" role="img" aria-label="Nested cross-validation. Outer loop: five rounds, each holding out one outer test fold. Inside round 1, the other four folds are split again into five inner folds, and every candidate is cross-validated there; the winner is refitted and scored once on the outer test fold. The five outer scores are averaged. With 20 candidates this is 5 times 20 times 5, 500 fits, plus 5 refits.">']
g.append(text(20, 22, 'Outer loop: judges', 'h', 'start', ' style="font-size:14px"'))
OB, OW = 96, 34
for i in range(5):
    yy = 40 + 34 * i
    s = [f'<g{"" if i == 0 else " class=" + chr(34) + "f" + chr(34)}>', text(OB - 10, yy + 17, f'outer {i + 1}', 'sm', 'end')]
    for j in range(5):
        s.append(blk(OB + j * (OW + 3), yy, OW, 24, TE if i == j else TR, '', op=None if i == j else 0.55, sw=2 if i == j else 1.2))
    s.append(M(OB + 5 * (OW + 3) + 8, yy + 12, rf'\(E_{i + 1}\)', 'ink', 'start', 14))
    s.append('</g>'); g.append(''.join(s))
g.append(key(20, 228, TE, 'outer test fold') + key(160, 228, TR, 'given to the inner loop'))
g.append('<g class="f">' + M(170, 246, r'\(\text{estimate} = \tfrac15\,(E_1 + \dots + E_5)\)', 'ink', 'middle', 15) + '</g>')
# zoom on round 1
IX, IY = 372, 40
g.append('<g class="f">')
g.append(f'<g class="p-slate"><path class="ps" d="M{OB + OW + 3},{40} L{IX - 6},{IY - 4} M{OB + 5 * (OW + 3) - 3},{64} L{IX - 6},{IY + 172}" style="fill:none;stroke-width:1.2;stroke-dasharray:4 4"/></g>')
g.append(f'<g class="p-purple"><rect class="pf" x="{IX - 6}" y="{IY - 4}" width="{640 - IX}" height="176" rx="12" style="stroke-width:1.4;fill-opacity:.3"/>'
         + text(IX + 6, IY + 16, 'Inner loop: chooses', 'pt h', 'start', ' style="font-size:14px"') + '</g>')
for i in range(5):
    for j in range(5):
        g.append(f'<g class="{VA if i == j else TR}"><rect class="pd" x="{IX + 10 + j * 26}" y="{IY + 30 + i * 15}" width="24" height="12" rx="2" style="opacity:{1 if i == j else 0.45}"/></g>')
g.append(text(IX + 150, IY + 50, '5 inner folds', 'sm', 'start') + text(IX + 150, IY + 68, '× 20 candidates', 'sm', 'start', ' style="font-weight:700"'))
g.append(blk(IX + 10, IY + 116, 112, 28, 'p-green', 'winner', 13, 1.6, bold=True) + '<g class="p-slate">' + arrow(IX + 126, IY + 130, IX + 152, IY + 130, 'ps', 1.6, 7) + '</g>')
g.append(text(IX + 158, IY + 126, 'refit, then score', 'sm', 'start') + text(IX + 158, IY + 142, 'once on outer test', 'sm', 'start'))
g.append('</g>')
g.append('<g class="f">' + text(372, 246, '5 × (20 × 5) = 500 fits + 5 refits', 'sm', 'start', ' style="font-family:var(--mono);font-weight:700"')
         + text(320, 286, 'The inner loop chooses the hyperparameter; the outer loop judges the whole procedure.', 'sm', 'middle', ' style="font-weight:700"') + '</g>')
g.append('</svg>'); out['nested'] = ''.join(g)

# ---- I. time-ordered data: forward chaining ----
TB, TW = 108, 78
g = ['<svg class="fig big" viewBox="0 0 640 210" role="img" aria-label="Forward-chaining splits for time-ordered data. Each round trains on an initial stretch of the timeline and validates on the block that comes next. Later rounds train on longer stretches. Validation data are always later than training data.">']
for r in range(4):
    yy = 16 + 36 * r
    s = [f'<g{"" if r == 0 else " class=" + chr(34) + "f" + chr(34)}>', text(TB - 12, yy + 17, f'round {r + 1}', 'sm', 'end')]
    s.append(blk(TB, yy, (r + 1) * (TW + 6) - 6, 26, TR, 'train', 12, 1.2, op=0.55))
    s.append(blk(TB + (r + 1) * (TW + 6), yy, TW, 26, VA, 'validate', 12, 2, bold=True))
    for j in range(r + 2, 5): s.append(unused(TB + j * (TW + 6), yy, TW, 26))
    s.append('</g>'); g.append(''.join(s))
g.append(f'<line class="axis" x1="{TB}" y1="166" x2="{TB + 5 * (TW + 6)}" y2="166"/><g class="p-slate"><path class="pd" d="M{TB + 5 * (TW + 6)},161 l10,5 l-10,5 z"/></g>')
g.append(text(TB, 184, 'earlier', 'sm', 'start') + text(TB + 5 * (TW + 6), 184, 'time →  later', 'sm', 'end'))
g.append(key(TB, 204, TR, 'train: the past') + key(TB + 150, 204, VA, 'validate: what comes next') + key(TB + 350, 204, None, 'unused: the future', dash=True))
g.append('</svg>'); out['time'] = ''.join(g)

# ---- J. report the mean and the spread, and the one-SE rule ----
NX0, NX1 = 40, 300
nx = lambda v: NX0 + (v - 0.06) / 0.09 * (NX1 - NX0)
g = ['<svg class="fig big" viewBox="0 0 640 290" role="img" aria-label="Left: the five fold errors of the cubic model on a number line, with their mean 0.100, a band of one standard deviation, 0.027, and a narrower band of one standard error, 0.012. Right: the cross-validated error against degree with one-standard-error bars. Degrees 3, 4 and 5 are within one standard error of the best; the one-standard-error rule takes the simplest, degree 3.">']
g.append(text(NX0, 22, 'Five fold errors, one summary', 'h', 'start', ' style="font-size:14px"'))
YA = 150
g.append(f'<g class="p-blue"><rect class="pd" x="{f(nx(CV - SD))}" y="{YA - 46}" width="{f(nx(CV + SD) - nx(CV - SD))}" height="92" rx="6" style="opacity:.14"/></g>')
g.append('<g class="f">' + f'<g class="p-blue"><rect class="pd" x="{f(nx(CV - SE))}" y="{YA - 46}" width="{f(nx(CV + SE) - nx(CV - SE))}" height="92" rx="6" style="opacity:.3"/></g>'
         + text(nx(CV), YA + 80, f'dark band: ± standard error (SE) = {SE:.3f}', 'sm', 'middle', ' style="font-weight:700"') + '</g>')
g.append(f'<line class="axis" x1="{NX0}" y1="{YA}" x2="{NX1}" y2="{YA}"/>')
for v in [0.06, 0.09, 0.12, 0.15]:
    g.append(f'<line x1="{f(nx(v))}" y1="{YA}" x2="{f(nx(v))}" y2="{YA + 5}" style="stroke:var(--ink-2)"/>' + text(nx(v), YA + 20, f'{v:.2f}', 'sm', 'middle'))
for i, e in enumerate(E):
    dy = -18 if i % 2 == 0 else 18
    g.append(f'<g class="{VA}"><circle class="pd" cx="{f(nx(e))}" cy="{YA}" r="7" style="stroke:var(--surface);stroke-width:1.5"/></g>')
g.append(f'<g class="p-blue"><line class="ps" x1="{f(nx(CV))}" y1="{YA - 52}" x2="{f(nx(CV))}" y2="{YA + 46}" style="stroke-width:2.6"/></g>')
g.append(text(nx(CV), YA - 58, f'mean {CV:.3f}', 'sm', 'middle', ' style="font-weight:700"'))
g.append(text(nx(CV), YA + 64, f'light band: ± s = {SD:.3f} (standard deviation)', 'sm', 'middle', ' style="font-weight:700"'))
g.append(f'<g class="{VA}">' + text(NX1, YA - 58, '● fold errors E₁ … E₅', 'pt sm', 'end', ' style="font-weight:700"') + '</g>')
g.append(M(nx(CV), 258, rf'\(\mathrm{{CV}} = {CV:.3f} \pm {SD:.3f}\ \text{{over 5 folds}}\)', 'ink', 'middle', 15))
# right: one-SE rule
QX0, QX1, QY0, QY1 = 380, 624, 44, 214
QL, QH = 0.06, 0.20
DSHOW = list(range(1, 9))
qx = lambda d: QX0 + 14 + (d - 1) * (QX1 - QX0 - 28) / (len(DSHOW) - 1)
qy = lambda v: QY1 - (min(v, QH) - QL) / (QH - QL) * (QY1 - QY0)
thr = CVd[best] + SEd[best]
g.append('<g class="f">' + text(QX0 - 20, 22, 'The one-standard-error rule', 'h', 'start', ' style="font-size:14px"'))
g.append(f'<line class="axis" x1="{QX0}" y1="{QY1}" x2="{QX1}" y2="{QY1}"/><line class="axis" x1="{QX0}" y1="{QY0}" x2="{QX0}" y2="{QY1}"/>')
for v in [0.06, 0.10, 0.14, 0.18]:
    g.append(text(QX0 - 6, qy(v) + 4, f'{v:.2f}', 'sm', 'end'))
g.append(f'<g class="p-green"><line class="ps" x1="{QX0}" y1="{f(qy(thr))}" x2="{QX1}" y2="{f(qy(thr))}" style="stroke-dasharray:6 4;stroke-width:1.8"/>'
         + text(QX0 + 6, qy(thr) - 6, f'best + 1 SE = {thr:.3f}', 'pt sm', 'start', ' style="font-weight:700"') + '</g>')
for d in DSHOW:
    xx = qx(d); mu, se = CVd[d], SEd[d]
    inside = d in one_se
    col = 'p-green' if d == one_se[0] else ('p-blue' if inside else 'p-slate')
    if mu > QH:
        g.append(f'<g class="{col}">' + arrow(xx, qy(QH) + 22, xx, qy(QH) + 4, 'ps', 2, 7) + '</g>' + text(xx, qy(QH) + 36, f'{mu:.2f}', 'sm', 'middle', ' style="font-size:10px"'))
    else:
        g.append(f'<g class="{col}"><line class="ps" x1="{f(xx)}" y1="{f(qy(mu - se))}" x2="{f(xx)}" y2="{f(qy(mu + se))}" style="stroke-width:2.2"/><circle class="pd" cx="{f(xx)}" cy="{f(qy(mu))}" r="{6 if d == one_se[0] else 4.5}"/></g>')
    g.append(text(xx, QY1 + 16, str(d), 'sm', 'middle', ' style="font-family:var(--mono)"'))
g.append(text((QX0 + QX1) / 2, QY1 + 34, 'polynomial degree', 'sm', 'middle'))
g.append(f'<g class="p-green">' + text((QX0 + QX1) / 2, QY1 + 62, f'degrees {", ".join(map(str, one_se[:-1]))} and {one_se[-1]} are tied: take the simplest, {one_se[0]}', 'pt sm', 'middle', ' style="font-weight:700"') + '</g>')
g.append('</g></svg>'); out['report'] = ''.join(g)

json.dump(out, open('fig45.json', 'w'))
print(json.dumps(nums, indent=1, default=float))
print({k: len(v) for k, v in out.items()})
