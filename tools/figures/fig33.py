"""Section 3.3 figures: the pipeline as a ring, sampling bias, rare cases, cleaning before/after,
the feature-engineering flow, a raw record turned into features, baseline vs. model, a rough map of
model families, a gradient-descent training run, train vs. test error, and a distribution shift.
Every number is computed here; the pump data are exactly those of the section's Python cell.
    cd tools/figures && uv run --no-project --python 3.12 --with numpy==1.26.4 python fig33.py"""
import json, math
import numpy as np
from svgkit import f, arrow, text, tex as M
from units import IC
out, nums = {}, {}

# ---------------------------------------------------------------- label bookkeeping
# Each figure records the boxes of its labels; overlaps (and labels leaving the viewBox) are reported.
CW = {'h': 8.5, 'sm': 6.0}
class Fig:
    def __init__(self, w, h): self.w, self.h, self.boxes = w, h, []
    def lab(self, x, y, s, cls='', anchor='start', fs=None, keep=True):
        cl = cls.split(); cw = 8.5 if 'h' in cl else 6.0 if 'sm' in cl else 7.2
        hh = fs or (15 if 'h' in cl else 11 if 'sm' in cl else 13)
        wd = len(s) * (cw if not fs else fs * 0.55)
        x0 = {'start': x, 'middle': x - wd / 2, 'end': x - wd}[anchor]
        if keep: self.boxes.append((x0, y - hh * 0.8, x0 + wd, y + hh * 0.25, s))
        return text(x, y, s, cls, anchor if anchor != 'start' else None)
    def block(self, x0, y0, x1, y1, name='(area)'): self.boxes.append((x0, y0, x1, y1, name))
    def check(self, name, pts=()):
        bad = []
        lbl = [b for b in self.boxes if b[4] != '(area)']
        for b in lbl:
            if b[0] < 4 or b[2] > self.w - 4 or b[1] < 2 or b[3] > self.h - 2: bad.append(f'outside: {b[4]!r} {tuple(round(v) for v in b[:4])}')
        for i, a in enumerate(self.boxes):
            for b in self.boxes[i + 1:]:
                if a[4] == '(area)' and b[4] == '(area)': continue
                if a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]: bad.append(f'overlap: {a[4]!r} / {b[4]!r}')
        for (px, py) in pts:
            for b in lbl:
                if b[0] - 3 < px < b[2] + 3 and b[1] - 3 < py < b[3] + 3: bad.append(f'point under {b[4]!r}'); break
        for m in bad: print(f'  [{name}] {m}')
        return not bad

def icon(name, x, y, s=1.0, w=1.9):
    return (f'<g transform="translate({f(x)},{f(y)}) scale({s})" style="fill:none;stroke:var(--pc);stroke-width:{w};'
            f'stroke-linecap:round;stroke-linejoin:round">{IC[name]}</g>')

# ---------------------------------------------------------------- the pump data of the Python cell (verbatim)
rng = np.random.default_rng(14)
n = 600
temp = rng.normal(70, 8, n)
vib = rng.normal(3.0, 1.0, n)
risk = 0.25 * (temp - 70) + 2.0 * (vib - 3.0) - 1.3
y = (rng.random(n) < 1 / (1 + np.exp(-risk))).astype(int)
X = np.c_[temp, vib]
X[rng.random(n) < 0.05, 1] = np.nan
order = rng.permutation(n)
tr, te = order[:450], order[450:]
median = np.nanmedian(X[tr], axis=0)
X = np.where(np.isnan(X), median, X)
mu, sd = X[tr].mean(axis=0), X[tr].std(axis=0)
Z = (X - mu) / sd
majority = np.bincount(y[tr]).argmax()
base_acc = np.mean(y[te] == majority)
c0 = Z[tr][y[tr] == 0].mean(axis=0); c1 = Z[tr][y[tr] == 1].mean(axis=0)
def predict(Z): return (np.linalg.norm(Z - c1, axis=1) < np.linalg.norm(Z - c0, axis=1)).astype(int)
acc_train = np.mean(predict(Z[tr]) == y[tr]); acc_test = np.mean(predict(Z[te]) == y[te])
Z_drift = (X[te] + [6.0, 0.0] - mu) / sd
acc_drift = np.mean(predict(Z_drift) == y[te])
# the cell prints these; the notes quote them
assert f'{y[tr].mean():.2f}' == '0.34' and f'{base_acc:.3f}' == '0.660' and f'{acc_train:.3f}' == '0.836'
assert f'{acc_test:.3f}' == '0.820' and f'{acc_drift:.3f}' == '0.693'
pred_te = predict(Z[te])
tp = int(np.sum((pred_te == 1) & (y[te] == 1))); fp = int(np.sum((pred_te == 1) & (y[te] == 0))); fn = int(np.sum((pred_te == 0) & (y[te] == 1)))
nums.update(fail_rate=y[tr].mean(), base=base_acc, acc_train=acc_train, acc_test=acc_test, acc_drift=acc_drift,
            precision=tp / (tp + fp), recall=tp / (tp + fn), tp=tp, fp=fp, fn=fn, n_fail_test=int(y[te].sum()))

# ================================================================ A. the eight stages as a ring
F = Fig(640, 300)
g = ['<svg class="fig big xl" viewBox="0 0 640 300" role="img" aria-label="The machine learning pipeline as a loop of eight stages: 1 formulate the problem, 2 collect data, 3 clean and preprocess, 4 engineer features, 5 choose a model, 6 train, 7 evaluate, 8 deploy and monitor. A dashed arrow leads from the last stage back to the first: a deployed model brings new data and new questions.">']
ST = [('1 Formulate', 'the problem', 'p-blue', 'target'), ('2 Collect', 'data', 'p-teal', 'dbx'), ('3 Clean', 'and preprocess', 'p-teal', 'filter'),
      ('4 Engineer', 'features', 'p-teal', 'gear'), ('5 Choose', 'a model', 'p-gold', 'net'), ('6 Train', 'minimize loss', 'p-gold', 'bowl'),
      ('7 Evaluate', 'on unseen data', 'p-gold', 'bars'), ('8 Deploy', 'and monitor', 'p-orange', 'eye')]
CX, CY, RX, RY, BW, BH = 320, 152, 236, 106, 140, 46
pos = [(CX + RX * math.cos(math.radians(-135 + 45 * k)), CY + RY * math.sin(math.radians(-135 + 45 * k))) for k in range(8)]
def edge(c, d, pad=5):
    """point where the ray from box center c towards d leaves the box (plus pad)"""
    dx, dy = d[0] - c[0], d[1] - c[1]; s = min((BW / 2 + pad) / abs(dx) if dx else 1e9, (BH / 2 + pad) / abs(dy) if dy else 1e9)
    return c[0] + dx * s, c[1] + dy * s
for k in range(8):
    a, b = pos[k], pos[(k + 1) % 8]
    p, q = edge(a, b), edge(b, a)
    if k < 7: g.append('<g class="p-slate">' + arrow(*p, *q, 'ps', 2) + '</g>')
    else:
        g.append('<g class="f"><g class="p-maroon">' + f'<line class="ps" x1="{f(p[0])}" y1="{f(p[1])}" x2="{f(q[0] + (p[0]-q[0]) * 0.18)}" y2="{f(q[1] + (p[1]-q[1]) * 0.18)}" style="stroke-dasharray:6 4;stroke-width:2.4"/>'
                 + arrow(q[0] + (p[0]-q[0]) * 0.2, q[1] + (p[1]-q[1]) * 0.2, *q, 'ps', 2.4) + F.lab(162, 124, 'new data, new questions', 'pt sm') + '</g></g>')
for k, (t1, t2, col, ic) in enumerate(ST):
    x, y0 = pos[k][0] - BW / 2, pos[k][1] - BH / 2
    F.block(x, y0, x + BW, y0 + BH)
    g.append(f'<g class="{col}"><rect class="pf" x="{f(x)}" y="{f(y0)}" width="{BW}" height="{BH}" rx="10" style="stroke-width:2"/>'
             + icon(ic, x + 8, y0 + 11, 1.0) + text(x + 38, y0 + 20, t1, 'pt h') + text(x + 38, y0 + 36, t2, 'sm') + '</g>')
g.append('<g class="p-maroon">' + F.lab(CX, CY + 6, 'one loop, eight stages', 'pt h', 'middle') + '</g>')
g.append(F.lab(CX, CY + 26, 'running example: a warning before a pump fails', 'sm', 'middle'))
g.append('</svg>'); out['ring'] = ''.join(g); F.check('ring')

# ================================================================ B. sampling bias
r = np.random.default_rng(33)
def cloud(n, mt, st, mv, sv): return np.c_[r.normal(mt, st, n), r.normal(mv, sv, n)]
train_b = cloud(120, 66, 3.0, 2.6, 0.4)                                     # one pump type (centrifugal)
use_b = np.r_[cloud(60, 66, 3.0, 2.6, 0.4), cloud(60, 75, 3.0, 3.5, 0.45), cloud(60, 70, 2.5, 4.6, 0.4)]   # three types in use
lo, hi = train_b.min(axis=0), train_b.max(axis=0)
outside = np.mean(np.any((use_b < lo) | (use_b > hi), axis=1))
nums.update(bias_outside=outside, bias_lo=lo.tolist(), bias_hi=hi.tolist())
F = Fig(640, 290)
ox, oy, x0v, x1v, y0v, y1v = 62, 244, 56, 86, 1.0, 6.0
PX = lambda t: ox + (t - x0v) / (x1v - x0v) * (626 - ox); PY = lambda v: oy - (v - y0v) / (y1v - y0v) * (oy - 40)
g = [f'<svg class="fig big" viewBox="0 0 640 290" role="img" aria-label="Scatter of bearing temperature against vibration. The training data, 120 pumps of one type, fill a small region. The 180 pumps in use belong to three types and spread much wider: {round(outside*100)} percent of them lie outside the range of the training data.">']
g.append(f'<line class="axis" x1="{ox}" y1="{oy}" x2="626" y2="{oy}"/><line class="axis" x1="{ox}" y1="{oy}" x2="{ox}" y2="40"/>')
for t in range(60, 86, 5): g.append(text(PX(t), oy + 16, str(t), 'sm', 'middle'))
for v in range(1, 7): g.append(text(ox - 8, PY(v) + 4, str(v), 'sm', 'end'))
g.append(F.lab(344, oy + 36, 'bearing temperature (°C)', '', 'middle'))
g.append(f'<text x="18" y="{f((oy + 40) / 2)}" text-anchor="middle" transform="rotate(-90 18 {f((oy + 40) / 2)})">vibration (mm/s)</text>')
g.append(f'<g class="f"><g class="p-blue"><rect class="ps" x="{f(PX(lo[0]))}" y="{f(PY(hi[1]))}" width="{f(PX(hi[0]) - PX(lo[0]))}" height="{f(PY(lo[1]) - PY(hi[1]))}" style="stroke-dasharray:6 4;stroke-width:1.6"/></g></g>')
g.append('<g class="p-blue">' + ''.join(f'<circle class="pd" cx="{f(PX(a))}" cy="{f(PY(b))}" r="3.4" style="opacity:.8"/>' for a, b in train_b) + '</g>')
g.append('<g class="f"><g class="p-orange">' + ''.join(f'<circle class="ps" cx="{f(PX(a))}" cy="{f(PY(b))}" r="3.6" style="stroke-width:1.5"/>' for a, b in use_b) + '<circle class="ps" cx="352" cy="16" r="5" style="stroke-width:1.8"/>' + F.lab(364, 21, 'pumps in use: three types', 'pt h') + '</g></g>')
# legend above the plot
g.append(f'<g class="p-blue"><circle class="pd" cx="{ox + 8}" cy="16" r="5"/>' + F.lab(ox + 20, 21, 'training data: one pump type', 'pt h') + '</g>')
pts = [(PX(a), PY(b)) for a, b in np.r_[train_b, use_b]]
g.append('</svg>'); out['bias'] = ''.join(g); F.check('bias', pts)

# ================================================================ C. rare cases: 1,000 pumps, 12 failures
r = np.random.default_rng(7)
N_P, N_F = 1000, 12
failed = set(r.choice(N_P, N_F, replace=False).tolist())
never_acc = 1 - N_F / N_P
nums.update(rare_never_acc=never_acc)
F = Fig(640, 214)
g = [f'<svg class="fig big" viewBox="0 0 640 214" role="img" aria-label="A grid of 1,000 small squares, one per pump; 12 of them, scattered, are marked as failed. A rule that always says no failure is right on {never_acc*100:.1f} percent of the pumps and finds none of the failures.">']
ok_d, bad_d = [], []
for i in range(N_P):
    cx, cy = 10 + (i % 50) * 9, 12 + (i // 50) * 9.6
    (bad_d if i in failed else ok_d).append(f'M{f(cx)},{f(cy)}h7v7h-7z')
F.block(10, 12, 10 + 50 * 9, 12 + 20 * 9.6)
g.append(f'<g class="p-slate"><path class="pd" style="opacity:.3" d="{"".join(ok_d)}"/></g>')
g.append(f'<g class="f"><g class="p-rose"><path class="pd" d="{"".join(bad_d)}"/>' + F.lab(478, 64, f'{N_F} failures', 'pt h') + '</g></g>')
tx = 478
g.append(F.lab(tx, 40, '1,000 pumps', 'h'))
g.append('<g class="f"><g class="p-slate">' + F.lab(tx, 110, 'Always "no failure":', 'pt sm') + F.lab(tx, 128, f'{never_acc*100:.1f}% accurate,', 'pt h')
         + F.lab(tx, 148, 'finds no failure', 'pt sm') + '</g></g>')
g.append('</svg>'); out['rare'] = ''.join(g); F.check('rare')

# ================================================================ D. cleaning: missing value, outlier, standardized
r = np.random.default_rng(5)
raw = np.round(r.normal(70, 4, 8), 1)
raw_show = raw.astype(object)
I_MISS, I_OUT = 2, 5
raw_vals = raw.copy(); raw_vals[I_MISS] = np.nan; raw_vals[I_OUT] = round(raw[I_OUT] * 10, 1)    # a missing reading and a wild one
valid = raw_vals[~np.isnan(raw_vals)]
med = float(np.median(valid)); mad = float(np.median(np.abs(valid - med)))
is_out = np.abs(raw_vals - med) > 5 * mad          # outlier rule: more than 5 median absolute deviations from the median
assert is_out.sum() == 1 and is_out[I_OUT]
good = raw_vals[~np.isnan(raw_vals) & ~is_out]; fill = float(np.median(good))
clean = np.where(np.isnan(raw_vals) | is_out, fill, raw_vals)
mu_c, sd_c = clean.mean(), clean.std()
zc = (clean - mu_c) / sd_c
nums.update(clean_raw=[None if np.isnan(v) else float(v) for v in raw_vals], clean_med=med, clean_mad=mad, clean_fill=fill, clean_mu=mu_c, clean_sd=sd_c, clean_z=zc.round(2).tolist())
F = Fig(640, 300)
g = [f'<svg class="fig big" viewBox="0 0 640 300" role="img" aria-label="Eight temperature readings in three columns. Raw: one reading is missing and one reads {raw_vals[I_OUT]:.1f}, far from the others. Cleaned: both are replaced by the median of the other six readings, {fill:.2f}. Standardized: each value minus the mean {mu_c:.2f}, divided by the standard deviation {sd_c:.2f}.">']
COLS = [(40, 'raw readings', 'p-slate'), (255, 'cleaned', 'p-green'), (470, 'standardized', 'p-blue')]
CWD, RH, Y0 = 130, 26, 58
for cx, title, col in COLS:
    g.append(f'<g class="{col}">' + F.lab(cx + CWD / 2, 22, title, 'pt h', 'middle') + '</g>')
g.append(F.lab(255 + CWD / 2, 42, 'gap and outlier: median', 'sm', 'middle'))
g.append(M(470 + CWD / 2, 42, r"\(x' = (x - \mu)/\sigma\)", 'sm', 'middle'))
for i in range(8):
    yy = Y0 + i * RH
    cells = []
    if i == I_MISS: cells.append(('p-rose', 'missing'))
    elif i == I_OUT: cells.append(('p-orange', f'{raw_vals[i]:.1f}'))
    else: cells.append(('p-slate', f'{raw_vals[i]:.1f}'))
    cells.append(('p-green', f'{clean[i]:.2f}') if (i in (I_MISS, I_OUT)) else ('p-slate', f'{clean[i]:.1f}'))
    cells.append(('p-blue', f'{zc[i]:+.2f}'.replace('-', '−')))
    for (cx, _, _), (col, s) in zip(COLS, cells):
        hi_c = col in ('p-rose', 'p-orange', 'p-green')
        g.append(f'<g class="{col}"><rect class="pf" x="{cx}" y="{yy}" width="{CWD}" height="{RH - 4}" rx="5"{"" if hi_c else " style=&quot;stroke-width:1&quot;".replace("&quot;", chr(34))}/>'
                 + text(cx + CWD / 2, yy + 16, s, 'pt h' if hi_c else 'ink', 'middle') + '</g>')
g.append('<g class="p-orange">' + F.lab(178, Y0 + I_OUT * RH + 15, 'outlier', 'pt sm') + '</g>')
g.append('<g class="p-green">' + F.lab(393, Y0 + I_MISS * RH + 15, 'filled', 'pt sm') + F.lab(393, Y0 + I_OUT * RH + 15, 'filled', 'pt sm') + '</g>')
g.append('<g class="p-slate">' + arrow(176, Y0 + 3.5 * RH - 2, 251, Y0 + 3.5 * RH - 2, 'ps', 1.8) + arrow(391, Y0 + 3.5 * RH - 2, 466, Y0 + 3.5 * RH - 2, 'ps', 1.8) + '</g>')
yb = Y0 + 8 * RH + 20
g.append(F.lab(255 + CWD / 2, yb, f'median = {fill:.2f}', 'sm', 'middle'))
g.append(M(470 + CWD / 2, yb, rf'\(\mu = {mu_c:.2f},\ \sigma = {sd_c:.2f}\)', 'sm', 'middle'))
g.append('</svg>'); out['clean'] = ''.join(g); F.check('clean')

# ================================================================ E. the feature-engineering flow
F = Fig(640, 214)
g = ['<svg class="fig big" viewBox="0 0 640 214" role="img" aria-label="Feature engineering as a flow: sources (sensors, the maintenance log, the pump catalog) feed raw data, which is cleaned and transformed into features, which the model turns into insights: which pump to check. Below, the three steps of feature engineering: select, create, scale.">']
SRC = ['sensors', 'maintenance log', 'pump catalog']
for k, s in enumerate(SRC):
    yy = 36 + k * 46
    g.append(f'<g class="p-slate"><rect class="pf" x="6" y="{yy}" width="104" height="34" rx="8"/>' + F.lab(58, yy + 21, s, 'sm', 'middle') + '</g>')
    g.append('<g class="p-slate">' + arrow(110, yy + 17, 128, 105 + (k - 1) * 14, 'ps', 1.6, 7) + '</g>')
BOX = [('raw', 'data', 'p-slate'), ('clean and', 'transform', 'p-teal'), ('features', '', 'p-teal'), ('model', '', 'p-gold'), ('insights', '', 'p-orange')]
for k, (a, b, col) in enumerate(BOX):
    x = 130 + k * 102
    g.append(f'<g class="{col}"><rect class="pf" x="{x}" y="70" width="86" height="70" rx="10" style="stroke-width:2"/>')
    if b: g.append(text(x + 43, 100, a, 'pt h', 'middle') + text(x + 43, 118, b, 'pt h', 'middle'))
    else: g.append(text(x + 43, 100, a, 'pt h', 'middle'))
    g.append('</g>')
    if k < 4: g.append('<g class="p-slate">' + arrow(x + 86, 105, x + 101, 105, 'ps', 1.8, 7) + '</g>')
g.append(M(130 + 2 * 102 + 43, 122, r'\(x \in \mathbb{R}^d\)', 'sm', 'middle'))
g.append(M(130 + 3 * 102 + 43, 122, r'\(f_\theta\)', 'sm', 'middle'))
g.append(text(130 + 4 * 102 + 43, 120, 'which pump', 'sm', 'middle') + text(130 + 4 * 102 + 43, 133, 'to check', 'sm', 'middle'))
g.append('<g class="f"><g class="p-teal">' + f'<path class="ps" d="M232,152 v10 h188 v-10" style="stroke-width:2"/>'
         + F.lab(326, 184, 'feature engineering', 'pt h', 'middle') + F.lab(326, 202, 'select, create, combine, scale', 'pt sm', 'middle') + '</g></g>')
g.append('</svg>'); out['fflow'] = ''.join(g); F.check('fflow')

# ================================================================ F. a raw record turned into features
import datetime
ts = datetime.datetime(2026, 3, 14, 2, 10)
hour, dayname, weekend = ts.hour, ts.strftime('%A'), int(ts.weekday() >= 5)
fsmp = 10000; tt = np.arange(fsmp) / fsmp; r = np.random.default_rng(8)
sig = 3.2 * np.sin(2 * np.pi * 50 * tt) + 1.6 * np.sin(2 * np.pi * 157 * tt + 0.4) + 0.4 * r.normal(size=fsmp)
level = float(np.sqrt(np.mean(sig ** 2))); peak = float(np.max(np.abs(sig)))
spec = np.abs(np.fft.rfft(sig)); freqs = np.fft.rfftfreq(fsmp, 1 / fsmp); fpeak = float(freqs[np.argmax(spec[1:]) + 1])
TYPES = ['centrifugal', 'gear', 'piston']; onehot = [int(tp_ == 'gear') for tp_ in TYPES]
vec = [hour, weekend, round(level, 2), round(peak, 2), round(fpeak), *onehot]
nums.update(rec_hour=hour, rec_day=dayname, rec_weekend=weekend, rec_level=level, rec_peak=peak, rec_freq=fpeak, rec_vec=vec)
F = Fig(640, 300)
g = [f'<svg class="fig big" viewBox="0 0 640 300" role="img" aria-label="Three raw fields of one pump record and the features made from them. A time stamp, 2026-03-14 02:10, gives hour 2, day {dayname}, weekend 1. One second of vibration signal, 10,000 samples, gives an overall level of {level:.2f} millimeters per second, a largest peak of {peak:.2f} and a strongest frequency of {fpeak:.0f} hertz. The pump type gear gives three columns, centrifugal 0, gear 1, piston 0. Together: a feature vector with 8 numbers.">']
def chip(x, y, s, col):
    w = len(s) * 7.2 + 18; F.block(x, y, x + w, y + 26)
    return f'<g class="{col}"><rect class="pf" x="{f(x)}" y="{y}" width="{f(w)}" height="26" rx="13"/>' + text(x + w / 2, y + 18, s, 'ink', 'middle') + '</g>', x + w + 8
ROWS = [('time stamp', 'p-purple'), ('vibration, 1 s', 'p-teal'), ('pump type', 'p-gold')]
for k, (nm, col) in enumerate(ROWS):
    yy = 8 + k * 84
    g.append(f'<g class="f"><g class="{col}"><rect class="pf" x="8" y="{yy}" width="224" height="68" rx="10" style="stroke-width:1.4"/>' + text(20, yy + 20, nm, 'pt h') + '</g>')
    if k == 0: g.append(f'<text x="20" y="{yy + 50}" style="fill:var(--ink);font:600 15px var(--mono)">2026-03-14 02:10</text>')
    elif k == 1:
        win = sig[:500:2]; pts_ = ' '.join(f'{f(20 + 200 * i / (len(win) - 1))},{f(yy + 46 - 16 * v / np.max(np.abs(win)))}' for i, v in enumerate(win))
        g.append(f'<g class="{col}"><polyline class="ps" points="{pts_}" style="stroke-width:1.2"/></g>')
        g.append(text(224, yy + 20, 'first 0.05 s shown', 'sm', 'end'))
    else: g.append(f'<text x="20" y="{yy + 50}" style="fill:var(--ink);font:600 15px var(--mono)">"gear"</text>')
    g.append('<g class="p-slate">' + arrow(236, yy + 34, 262, yy + 34, 'ps', 1.8, 8) + '</g>')
    chips = {0: [f'hour = {hour}', f'day = {dayname}', f'weekend = {weekend}'],
             1: [f'level = {level:.2f}', f'peak = {peak:.2f}', f'frequency = {fpeak:.0f} Hz'],
             2: ['centrifugal = 0', 'gear = 1', 'piston = 0']}[k]
    x = 268
    for s in chips:
        c, x = chip(x, yy + 21, s, col); g.append(c)
    g.append('</g>')
    assert x <= 640, (k, x)
vs = ', '.join(str(v) for v in vec)
g.append('<g class="f"><g class="p-maroon">' + M(320, 284, rf'\(x = [{vs}]\): {len(vec)} numbers', 'pt h', 'middle') + '</g></g>')
g.append('</svg>'); out['record'] = ''.join(g); F.check('record')

# ================================================================ G. a score next to its baseline
F = Fig(640, 236)
q_fail = 0.15; q_base = 1 - q_fail; q_model = 0.85
groups = [(f'The question: {q_fail*100:.0f}% of pumps fail', [('always "no failure"', q_base, 'p-slate'), ('the new model', q_model, 'p-blue')]),
          (f'The Python cell: {y[tr].mean()*100:.0f}% of pumps fail', [('always "no failure"', base_acc, 'p-slate'), ('nearest-centroid model', acc_test, 'p-blue')])]
nums.update(q_gain=q_model - q_base, cell_gain=acc_test - base_acc)
g = [f'<svg class="fig big" viewBox="0 0 640 236" role="img" aria-label="Test accuracy next to the baseline. In the question, 15 percent of pumps fail: always predicting no failure scores {q_base*100:.1f} percent, the same as the new model, a gain of 0 points. In the Python cell, {y[tr].mean()*100:.0f} percent fail: the baseline scores {base_acc*100:.1f} percent and the nearest-centroid model {acc_test*100:.1f} percent, a gain of {(acc_test-base_acc)*100:.1f} points.">']
BX0, BWID = 196, 360
for gi, (title, rows_) in enumerate(groups):
    yt = 22 + gi * 104
    g.append(f'<g class="f">' + F.lab(10, yt, title, 'h'))
    gain = (rows_[1][1] - rows_[0][1]) * 100
    g.append('<g class="p-maroon">' + F.lab(630, yt, f'gain: {gain:+.1f} points'.replace('+0.0', '0'), 'pt h', 'end') + '</g>')
    for k, (lab_, v, col) in enumerate(rows_):
        yy = yt + 12 + k * 32
        g.append(F.lab(BX0 - 8, yy + 17, lab_, '', 'end'))
        g.append(f'<g class="{col}"><rect class="pd" x="{BX0}" y="{yy}" width="{f(v * BWID)}" height="24" rx="4" style="opacity:.85"/></g>')
        F.block(BX0, yy, BX0 + v * BWID, yy + 24)
        g.append(F.lab(BX0 + v * BWID + 8, yy + 17, f'{v*100:.1f}%', 'ink'))
    g.append('</g>')
g.append(''.join(f'<line class="axis" x1="{BX0}" y1="{30 + gi * 104}" x2="{BX0}" y2="{(98 if gi == 0 else 216)}"/>' for gi in range(2)))
for v in (0, 50, 100): g.append(text(BX0 + v / 100 * BWID, 230, f'{v}%', 'sm', 'middle'))
g.append('</svg>'); out['basebars'] = ''.join(g); F.check('basebars')

# ================================================================ H. a rough map of model families (qualitative)
F = Fig(640, 270)
g = ['<svg class="fig big" viewBox="0 0 640 270" role="img" aria-label="A rough, qualitative map of model families by flexibility (left to right) and by how easy they are to explain (bottom to top): linear models, small decision trees, nearest neighbors, random forests and boosted trees, neural networks. The more flexible a family, the more data it needs and the harder it is to explain.">']
PXm = lambda u: 56 + u * 560; PYm = lambda v: 224 - v * 196
g.append(f'<line class="axis" x1="56" y1="224" x2="620" y2="224"/><line class="axis" x1="56" y1="224" x2="56" y2="22"/>')
g.append('<g class="p-slate">' + arrow(56, 224, 624, 224, 'ps', 1.4, 8) + arrow(56, 224, 56, 18, 'ps', 1.4, 8) + '</g>')
FAM = [('linear model', .1, .88, 'p-blue', 'start'), ('small decision tree', .27, .7, 'p-teal', 'start'), ('nearest neighbors', .45, .5, 'p-green', 'start'),
       ('random forest, boosted trees', .68, .3, 'p-purple', 'end'), ('neural network', .9, .1, 'p-orange', 'end')]
for name, u, v, col, anc in FAM:
    cx, cy = PXm(u), PYm(v)
    F.block(cx - 9, cy - 9, cx + 9, cy + 9)
    g.append(f'<g class="f"><g class="{col}"><circle class="pf" cx="{f(cx)}" cy="{f(cy)}" r="9" style="stroke-width:2"/>'
             + F.lab(cx + (15 if anc == 'start' else -15), cy + 5, name, 'pt h', anc) + '</g></g>')
g.append(F.lab(616, 22, 'a rough guide, not a measurement', 'sm', 'end'))
g.append(F.lab(56, 246, 'simple: little data needed', 'sm'))
g.append(F.lab(620, 246, 'flexible: needs much more data', 'sm', 'end'))
g.append(F.lab(338, 264, 'flexibility', '', 'middle'))
g.append('<text x="22" y="123" text-anchor="middle" transform="rotate(-90 22 123)">easy to explain</text>')
g.append('</svg>'); out['families'] = ''.join(g); F.check('families')

# ================================================================ I. training: gradient descent on the pump data
A = np.c_[np.ones(len(tr)), Z[tr]]; yt_ = y[tr]
def ce(th):
    p = 1 / (1 + np.exp(-A @ th)); return float(-np.mean(yt_ * np.log(p) + (1 - yt_) * np.log(1 - p)))
th = np.zeros(3); eta, STEPS = 0.5, 40; Ls = [ce(th)]
for _ in range(STEPS):
    p = 1 / (1 + np.exp(-A @ th)); th = th - eta * A.T @ (p - yt_) / len(tr); Ls.append(ce(th))
p_te = 1 / (1 + np.exp(-np.c_[np.ones(len(te)), Z[te]] @ th)); gd_test_acc = float(np.mean((p_te > 0.5) == y[te]))
assert all(b <= a + 1e-12 for a, b in zip(Ls, Ls[1:]))
nums.update(gd_eta=eta, gd_steps=STEPS, gd_L0=Ls[0], gd_L10=Ls[10], gd_Lend=Ls[-1], gd_theta=th.tolist(), gd_test_acc=gd_test_acc)
# the bowl: the same loss along one weight (vibration), the other two parameters held at their trained values
L1 = lambda w: ce(np.array([th[0], th[1], w]))
g1 = lambda w: float(A[:, 2] @ (1 / (1 + np.exp(-A @ np.array([th[0], th[1], w]))) - yt_) / len(tr))
wstar = -1.0
for _ in range(50): wstar -= g1(wstar) / float(np.mean(A[:, 2] ** 2 * (lambda p: p * (1 - p))(1 / (1 + np.exp(-A @ np.array([th[0], th[1], wstar]))))))   # Newton
assert abs(g1(wstar)) < 1e-10
ETA1, W0, K1 = 3.0, -1.0, 8
its = [W0]
for _ in range(K1): its.append(its[-1] - ETA1 * g1(its[-1]))
assert all(L1(b) < L1(a) for a, b in zip(its, its[1:]))
nums.update(bowl_eta=ETA1, bowl_w0=W0, bowl_steps=K1, bowl_its=its, bowl_L=[L1(w) for w in its], bowl_wstar=wstar, bowl_Lstar=L1(wstar))
F = Fig(640, 222)
LMIN, LMAX = 0.3, 1.1
PYb = lambda L: 176 - (L - LMIN) / (LMAX - LMIN) * 156
WMIN, WMAX = -1.5, 4.8
PXb = lambda w: 56 + (w - WMIN) / (WMAX - WMIN) * 244
PXg = lambda s: 380 + s / STEPS * 244
g = [f'<svg class="fig big" viewBox="0 0 640 222" role="img" aria-label="Left: the training loss of the pump model along one weight, the weight on vibration, with the other two parameters held at their trained values. It is a bowl with its lowest point, {L1(wstar):.3f}, at w = {wstar:.2f}. Gradient descent with learning rate {ETA1:g} starts at w = {W0:g} and rolls down in {K1} steps to w = {its[-1]:.2f}, taking big steps where the bowl is steep and small ones near the bottom. Right: the loss of all three parameters during {STEPS} steps of gradient descent with learning rate {eta}: it falls from {Ls[0]:.3f} to {Ls[-1]:.3f}, fast at first and then slowly.">']
for x0_ in (56, 380):
    g.append(f'<line class="axis" x1="{x0_}" y1="176" x2="{x0_ + 246}" y2="176"/><line class="axis" x1="{x0_}" y1="176" x2="{x0_}" y2="20"/>')
    for L in np.arange(0.4, LMAX + 1e-9, 0.2): g.append(text(x0_ - 6, PYb(L) + 4, f'{L:.1f}', 'sm', 'end'))
g.append('<text x="16" y="98" text-anchor="middle" transform="rotate(-90 16 98)">training loss</text>')
# left panel: the bowl and the rolling iterates
for w in range(-1, 5): g.append(text(PXb(w), 192, str(w).replace('-', '−'), 'sm', 'middle'))
g.append(F.lab(178, 212, 'weight on vibration, w', '', 'middle'))
g.append('<g class="p-slate"><polyline class="ps" points="' + ' '.join(f'{f(PXb(w))},{f(PYb(L1(w)))}' for w in np.linspace(WMIN, WMAX, 120)) + '" style="stroke-width:2.4"/></g>')
g.append('<g class="p-slate">' + F.lab(300, 14, 'the loss along one weight', 'pt h', 'end') + '</g>')
pts_b = [(PXb(w), PYb(L1(w))) for w in its]
arr = []
for (x1_, y1_), (x2_, y2_) in zip(pts_b, pts_b[1:]):
    if math.hypot(x2_ - x1_, y2_ - y1_) > 16:
        ux, uy = (x2_ - x1_), (y2_ - y1_); Ln = math.hypot(ux, uy); ux, uy = ux / Ln, uy / Ln
        arr.append(arrow(x1_ + 5 * ux, y1_ + 5 * uy - 4, x2_ - 5 * ux, y2_ - 5 * uy - 4, 'ps', 1.8, 7))
g.append('<g class="f"><g class="p-gold">' + ''.join(arr) + ''.join(f'<circle class="pd" cx="{f(x)}" cy="{f(y_)}" r="3.6"/>' for x, y_ in pts_b)
         + F.lab(pts_b[0][0] + 10, pts_b[0][1] - 8, 'start', 'pt h') + '</g></g>')
xs_, ys_ = PXb(wstar), PYb(L1(wstar))
g.append(f'<g class="p-maroon"><line class="ps" x1="{f(xs_)}" y1="128" x2="{f(xs_)}" y2="{f(ys_ - 6)}" style="stroke-dasharray:4 3;stroke-width:1.6"/>' + F.lab(xs_, 122, 'minimum', 'pt h', 'middle') + '</g>')
# right panel: loss per step, all three parameters
for st_ in range(0, STEPS + 1, 10): g.append(text(PXg(st_), 192, str(st_), 'sm', 'middle'))
g.append(F.lab(502, 212, 'gradient-descent step', '', 'middle'))
g.append('<g class="p-gold">' + F.lab(626, 14, 'all three parameters, step by step', 'pt h', 'end') + '</g>')
g.append('<g class="p-gold"><polyline class="ps" points="' + ' '.join(f'{f(PXg(s_))},{f(PYb(L))}' for s_, L in enumerate(Ls)) + '" style="stroke-width:2.6"/>'
         + ''.join(f'<circle class="pd" cx="{f(PXg(s_))}" cy="{f(PYb(L))}" r="2.4"/>' for s_, L in enumerate(Ls)) + '</g>')
g.append('<g class="p-gold">' + F.lab(392, PYb(Ls[0]) - 6, f'start: {Ls[0]:.3f}', 'pt h') + F.lab(626, PYb(Ls[-1]) - 22, f'after {STEPS}: {Ls[-1]:.3f}', 'pt h', 'end') + '</g>')
g.append('</svg>'); out['gdloss'] = ''.join(g)
F.check('gdloss', pts_b + [(PXb(w), PYb(L1(w))) for w in np.linspace(WMIN, WMAX, 60)] + [(PXg(s_), PYb(L)) for s_, L in enumerate(Ls)])

# ================================================================ J. evaluation: split, train vs. test error, the gap
D = np.linalg.norm(Z[te][:, None, :] - Z[tr][None, :, :], axis=2)
nn_test = np.mean(y[tr][np.argmin(D, axis=1)] == y[te])
Dtr = np.linalg.norm(Z[tr][:, None, :] - Z[tr][None, :, :], axis=2); nn_train = np.mean(y[tr][np.argmin(Dtr, axis=1)] == y[tr])
E = [('nearest centroid', 1 - acc_train, 1 - acc_test), ('1-nearest neighbor', 1 - nn_train, 1 - nn_test)]
nums.update(nn_train_acc=nn_train, nn_test_acc=nn_test, gaps=[(nm, e1, e2, e2 - e1) for nm, e1, e2 in E])
F = Fig(640, 248)
g = [f'<svg class="fig big" viewBox="0 0 640 248" role="img" aria-label="Top: the 600 pump records split into 450 for training and 150 for testing. Bottom: training and test error of two models. Nearest centroid: {E[0][1]*100:.1f} percent on the training rows, {E[0][2]*100:.1f} percent on the test rows, a gap of {(E[0][2]-E[0][1])*100:.1f} points. One-nearest neighbor: {E[1][1]*100:.1f} percent on the training rows, {E[1][2]*100:.1f} percent on the test rows, a gap of {(E[1][2]-E[1][1])*100:.1f} points.">']
SX0, SW = 20, 600
g.append(f'<g class="p-blue"><rect class="pf" x="{SX0}" y="10" width="{f(SW * len(tr) / n)}" height="34" rx="6"/>' + F.lab(SX0 + SW * len(tr) / n / 2, 32, f'training: {len(tr)} pumps', 'pt h', 'middle') + '</g>')
g.append(f'<g class="p-gold"><rect class="pf" x="{f(SX0 + SW * len(tr) / n + 4)}" y="10" width="{f(SW * len(te) / n - 4)}" height="34" rx="6"/>' + F.lab(SX0 + SW * (len(tr) + len(te) / 2) / n + 2, 32, f'test: {len(te)} pumps', 'pt h', 'middle') + '</g>')
EB, EMAX = 204, 0.3; PYe = lambda e: EB - e / EMAX * 128
g.append(f'<line class="axis" x1="60" y1="{EB}" x2="630" y2="{EB}"/>')
for gi, (nm, e1, e2) in enumerate(E):
    cxg = 190 + gi * 250
    g.append('<g class="f">')
    for k, (e, col, lb) in enumerate([(e1, 'p-blue', 'train'), (e2, 'p-gold', 'test')]):
        x = cxg - 66 + k * 70
        g.append(f'<g class="{col}"><rect class="pd" x="{x}" y="{f(PYe(e) if e > 0 else EB - 2)}" width="60" height="{f(EB - PYe(e) if e > 0 else 2)}" rx="3" style="opacity:.85"/>'
                 + text(x + 30, PYe(e) - 7, f'{e*100:.1f}%', 'pt h', 'middle') + text(x + 30, EB + 15, lb, 'pt sm', 'middle') + '</g>')
        F.block(x, PYe(e) - 20, x + 60, EB)
    xb = cxg + 82
    g.append(f'<g class="p-maroon"><path class="ps" d="M{xb - 5},{f(PYe(e1))} h5 V{f(PYe(e2))} h-5" style="stroke-width:2"/>'
             + F.lab(xb + 8, (PYe(e1) + PYe(e2)) / 2 - 2, 'gap', 'pt sm') + F.lab(xb + 8, (PYe(e1) + PYe(e2)) / 2 + 13, f'{(e2-e1)*100:.1f} points', 'pt h') + '</g>')
    g.append(F.lab(cxg + 4, EB + 36, nm, 'h', 'middle') + '</g>')
g.append('</svg>'); out['gap'] = ''.join(g); F.check('gap')

# ================================================================ K. distribution shift: training vs. live temperature
t_train = X[te, 0]; t_live = X[te, 0] + 6.0      # the 150 test pumps, read by the old and by the recalibrated sensor
bins = np.arange(40, 106, 3.0)
h_tr = np.histogram(t_train, bins)[0] / len(t_train); h_lv = np.histogram(t_live, bins)[0] / len(t_live)
nums.update(shift_mean_train=float(t_train.mean()), shift_mean_live=float(t_live.mean()))
F = Fig(640, 236)
hm = max(h_tr.max(), h_lv.max()); PXs = lambda t: 40 + (t - 40) / 66 * 584; PYs = lambda v: 196 - v / hm * 140
g = [f'<svg class="fig big" viewBox="0 0 640 236" role="img" aria-label="Histograms of the bearing temperature of the 150 test pumps. As the old sensor read them: mean {t_train.mean():.1f} degrees. As a recalibrated sensor that reads 6 degrees high reads them: mean {t_live.mean():.1f} degrees. The same model scores {acc_test:.3f} before and {acc_drift:.3f} after.">']
g.append('<g class="p-blue">' + ''.join(f'<rect class="pf" x="{f(PXs(b) + 1)}" y="{f(PYs(v))}" width="{f(PXs(b + 3) - PXs(b) - 2)}" height="{f(196 - PYs(v))}" style="fill-opacity:.8;stroke-width:1"/>' for b, v in zip(bins[:-1], h_tr) if v) + '</g>')
stp = [f'{f(PXs(bins[0]))},196']
for b, v in zip(bins[:-1], h_lv): stp += [f'{f(PXs(b))},{f(PYs(v))}', f'{f(PXs(b + 3))},{f(PYs(v))}']
stp.append(f'{f(PXs(bins[-1]))},196')
g.append('<g class="f"><g class="p-orange"><polyline class="ps" points="' + ' '.join(stp) + '" style="stroke-width:2.6"/>')
mt, ml = t_train.mean(), t_live.mean()
g.append(f'<line class="ps" x1="{f(PXs(ml))}" y1="40" x2="{f(PXs(ml))}" y2="196" style="stroke-dasharray:6 4;stroke-width:1.8"/>' + F.lab(PXs(ml) + 8, 30, f'new sensor: mean {ml:.1f} °C', 'pt h') + '</g></g>')
g.append(f'<g class="p-blue"><line class="ps" x1="{f(PXs(mt))}" y1="40" x2="{f(PXs(mt))}" y2="196" style="stroke-dasharray:6 4;stroke-width:1.8"/>' + F.lab(PXs(mt) - 8, 30, f'old sensor: mean {mt:.1f} °C', 'pt h', 'end') + '</g>')
g.append('<line class="axis" x1="40" y1="196" x2="626" y2="196"/>')
for t in range(40, 106, 10): g.append(text(PXs(t), 212, str(t), 'sm', 'middle'))
g.append(F.lab(333, 230, 'bearing temperature (°C)', '', 'middle'))
g.append('</svg>'); out['shift'] = ''.join(g); F.check('shift')

out['nums'] = nums
json.dump(out, open('fig33.json', 'w'), indent=1, default=float)
for k, v in nums.items(): print(k, v)
