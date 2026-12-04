"""Section 4.4 figures (Chapter 1 layout), recreated from the Supervised ML deck (slides 82-86) and extended:
scores to decisions, the confusion matrix, 1000 parts as two waffle charts, precision and recall on the matrix,
F1 in one picture, ten scores and three thresholds, TPR and FPR as areas, three ROC curves, the ten-score ROC
staircase, AUC as an area, AUC as a ranking of pairs, precision-recall curves, and a three-class matrix.
Every number is computed here. The score model is the one of the c4metrics simulation: negative scores ~ N(0, 1),
positive scores ~ N(d, 1).
    cd tools/figures && uv run --no-project --python 3.12 --with numpy==1.26.4 python fig44.py
Writes fig44.json and prints the numbers quoted in the section text."""
import json, math
import numpy as np
from svgkit import f, arrow, text, tex as M
out, nums = {}, {}
POS, NEG = 'p-blue', 'p-rose'                      # actual positive (defect) / actual negative (OK part)
CELL = {'TP': 'p-green', 'FN': 'p-orange', 'FP': 'p-gold', 'TN': 'p-teal'}
WORD = {'TP': 'caught', 'FN': 'missed', 'FP': 'false alarm', 'TN': 'passed'}
Phi = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))
phi = lambda x: math.exp(-x * x / 2) / math.sqrt(2 * math.pi)

def fo(x, y, w, h, content, fs=14, cls='ink', align='center'):
    return (f'<foreignObject x="{f(x)}" y="{f(y)}" width="{f(w)}" height="{f(h)}"><div xmlns="http://www.w3.org/1999/xhtml" class="fo {cls}" '
            f'style="font-size:{fs}px;text-align:{align};height:100%;display:flex;flex-direction:column;justify-content:center;line-height:1.25"><div style="white-space:normal">{content}</div></div></foreignObject>')
def poly(pts): return 'M' + ' L'.join(f'{f(a)},{f(b)}' for a, b in pts)
def chip(x, y, w, h, col, s, fs=13, cls='ink', sw=1.6, op=None):
    o = f';fill-opacity:{op}' if op is not None else ''
    return f'<g class="{col}"><rect class="pf" x="{f(x)}" y="{f(y)}" width="{f(w)}" height="{f(h)}" rx="8" style="stroke-width:{sw}{o}"/></g>' + fo(x + 3, y, w - 6, h, s, fs, cls)

# ---------------- the inspection system: 1000 parts, 50 defective ----------------
CM = dict(TP=40, FN=10, FP=30, TN=920)
N = sum(CM.values())
prec, rec = CM['TP'] / (CM['TP'] + CM['FP']), CM['TP'] / (CM['TP'] + CM['FN'])
f1 = 2 * prec * rec / (prec + rec)
acc = (CM['TP'] + CM['TN']) / N
nums['inspection'] = dict(acc=acc, prec=round(prec, 3), rec=rec, f1=round(f1, 3), lazy_acc=950 / N, avg=round((prec + rec) / 2, 3))
assert abs(f1 - 2 * 40 / (80 + 30 + 10)) < 1e-12

# ---- A. from scores to decisions (deck slide 82: labels, scores, threshold, four counts) ----
T0 = 0.5
parts = [('1', 1, 0.91), ('2', 1, 0.32), ('3', 0, 0.64), ('4', 0, 0.08)]
def outcome(y, s):
    yh = int(s >= T0); return ('T' if yh == y else 'F') + ('P' if yh else 'N'), yh
g = ['<svg class="fig big" viewBox="0 0 640 336" role="img" aria-label="Four parts pass through the model. Part 1 is defective with score 0.91: flagged, a true positive. Part 2 is defective with score 0.32: passed, a false negative. Part 3 is good with score 0.64: flagged, a false positive. Part 4 is good with score 0.08: passed, a true negative. The threshold is 0.5.">']
g.append(M(320, 20, r'decision: \(\hat y = 1\) (flag) if the score \(s \ge t\), otherwise \(\hat y = 0\) (pass); here \(t = 0.5\)', 'ink', 'middle', 15))
BX0, BW = 200, 150; tx = BX0 + T0 * BW
for x, s, a in [(38, 'part', 'middle'), (133, 'actual label', 'middle'), (BX0 + BW / 2, 'model score s', 'middle'), (465, 'decision', 'middle'), (578, 'outcome', 'middle')]:
    g.append(text(x, 60, s, 'sm', a, ' style="font-weight:700"'))
g.append(f'<g class="p-slate"><line class="ps" x1="{f(tx)}" y1="70" x2="{f(tx)}" y2="292" style="stroke-dasharray:5 4;stroke-width:1.8"/></g>' + text(tx, 306, 't = 0.5', 'sm', 'middle'))
for k, (name, y, s) in enumerate(parts):
    yy = 78 + 54 * k; oc, yh = outcome(y, s)
    row = ['<g class="f">']
    row.append(f'<g class="p-slate"><rect class="pf" x="8" y="{yy}" width="60" height="38" rx="8" style="stroke-width:1.4"/></g>' + fo(8, yy, 60, 38, f'part {name}', 13))
    row.append(chip(84, yy, 98, 38, POS if y else NEG, ('defect' if y else 'OK') + f' · y = {y}', 13))
    row.append(f'<rect x="{BX0}" y="{yy + 12}" width="{BW}" height="14" rx="4" style="fill:var(--sunk);stroke:var(--line)"/>'
               f'<g class="{POS if y else NEG}"><rect class="pd" x="{BX0}" y="{yy + 12}" width="{f(s * BW)}" height="14" rx="4"/></g>'
               + text(BX0 + BW + 8, yy + 24, f'{s:.2f}', '', 'start', ' style="font-family:var(--mono);font-weight:600"'))
    row.append(f'<g class="p-slate">' + arrow(BX0 + BW + 50, yy + 19, 420, yy + 19, 'ps', 1.6, 8) + '</g>')
    row.append(chip(422, yy, 86, 38, 'p-slate', (f'flag · ŷ = 1' if yh else f'pass · ŷ = 0'), 13, op=0.5))
    row.append(f'<g class="p-slate">' + arrow(510, yy + 19, 522, yy + 19, 'ps', 1.6, 7) + '</g>')
    row.append(chip(524, yy, 110, 38, CELL[oc], f'<b>{oc}</b> · {WORD[oc]}', 13))
    row.append('</g>'); g.append(''.join(row))
    assert oc == ['TP', 'FN', 'FP', 'TN'][k]
g.append('<g class="f">' + text(320, 328, 'Second letter: what the model said (P or N). First letter: was it right (T or F)?', 'sm', 'middle') + '</g>')
g.append('</svg>'); out['setup'] = ''.join(g)

# ---- B. the confusion matrix of the inspection system (deck slide 82, left card) ----
g = ['<svg class="fig big" viewBox="0 0 640 262" role="img" aria-label="Confusion matrix for 1000 parts. Rows are the actual class, columns the prediction. Of 50 defective parts, 40 are flagged (true positives) and 10 are missed (false negatives). Of 950 good parts, 30 are flagged (false positives) and 920 are passed (true negatives).">']
CX, CY, CWd, CHt = [236, 400], [44, 126], 156, 74
g.append(text((CX[0] + CX[1] + CWd) / 2, 14, 'predicted', 'sm', 'middle', ' style="font-weight:700"'))
g.append(text(CX[0] + CWd / 2, 34, 'flagged (ŷ = 1)', 'sm', 'middle') + text(CX[1] + CWd / 2, 34, 'passed (ŷ = 0)', 'sm', 'middle'))
g.append(f'<text class="sm" x="24" y="{(CY[0] + CY[1] + CHt) / 2}" text-anchor="middle" transform="rotate(-90 24 {(CY[0] + CY[1] + CHt) / 2})" style="font-weight:700">actual</text>')
g.append(f'<g class="{POS}">' + text(226, CY[0] + 34, 'defective', 'pt h', 'end') + text(226, CY[0] + 54, 'y = 1 · 50 parts', 'sm', 'end') + '</g>')
g.append(f'<g class="{NEG}">' + text(226, CY[1] + 34, 'OK', 'pt h', 'end') + text(226, CY[1] + 54, 'y = 0 · 950 parts', 'sm', 'end') + '</g>')
for (r, c, k) in [(0, 0, 'TP'), (0, 1, 'FN'), (1, 0, 'FP'), (1, 1, 'TN')]:
    x, y = CX[c], CY[r]
    g.append(f'<g class="f"><g class="{CELL[k]}"><rect class="pf" x="{x}" y="{y}" width="{CWd}" height="{CHt}" rx="8" style="stroke-width:1.8"/>'
             + text(x + CWd / 2, y + 38, str(CM[k]), 'pt', 'middle', ' style="font:700 30px var(--mono)"')
             + text(x + CWd / 2, y + 62, f'{k} · {WORD[k]}', 'pt h', 'middle', ' style="font-size:14px"') + '</g></g>')
g.append('<g class="f">' + text(CX[0] + CWd / 2, 226, f'{CM["TP"] + CM["FP"]} flagged', 'sm', 'middle') + text(CX[1] + CWd / 2, 226, f'{CM["FN"] + CM["TN"]} passed', 'sm', 'middle')
         + text(320 + 156, 252, f'all four cells add up to {N} parts', 'sm', 'middle')
         + f'<g class="p-green">' + text(590, 62, 'green, teal:', 'pt sm', 'middle') + text(590, 78, 'right', 'pt sm', 'middle') + '</g>'
         + f'<g class="p-orange">' + text(590, 144, 'orange, gold:', 'pt sm', 'middle') + text(590, 160, 'the two errors', 'pt sm', 'middle') + '</g></g>')
g.append('</svg>'); out['conf'] = ''.join(g)

# ---- C. 1000 parts as two waffle charts: the model (96%) and "pass everything" (95%) ----
P7, COLS, ROWS = 7.4, 40, 25
def waffle(x0, y0, seq):
    """seq: list of (kind, count) filled row by row; each run of one kind in one row is one rect with a pattern fill."""
    cells = [k for k, n in seq for _ in range(n)]; assert len(cells) == COLS * ROWS
    s = []
    for r in range(ROWS):
        row = cells[r * COLS:(r + 1) * COLS]; c = 0
        while c < COLS:
            e = c
            while e < COLS and row[e] == row[c]: e += 1
            s.append(f'<rect x="{f(x0 + c * P7)}" y="{f(y0 + r * P7)}" width="{f((e - c) * P7)}" height="{f(P7)}" style="fill:url(#c04s04-wf-{row[c].lower()})"/>')
            c = e
    return ''.join(s)
g = ['<svg class="fig big" viewBox="0 0 640 312" role="img" aria-label="Two grids of 1000 squares, one per part. Left, the model: 40 defects caught, 10 missed, 30 false alarms and 920 good parts passed, 96 percent correct. Right, a model that passes every part: all 50 defects missed and all 950 good parts passed, 95 percent correct.">']
g.append('<defs>' + ''.join(f'<g class="{CELL[k]}"><pattern id="c04s04-wf-{k.lower()}" patternUnits="userSpaceOnUse" width="{P7}" height="{P7}">'
                            f'<rect class="pd" x=".5" y=".5" width="6.2" height="6.2" rx="1.2"/></pattern></g>' for k in CELL) + '</defs>')
X0a, X0b, Y0 = 2 * P7, 44 * P7, 9 * P7
lazy_acc = (0 + 950) / N
panels = [(X0a, 'The model', acc, [('TP', 40), ('FN', 10), ('FP', 30), ('TN', 920)], '40 caught · 10 missed · 30 false alarms'),
          (X0b, 'Pass every part', lazy_acc, [('FN', 50), ('TN', 950)], '0 caught · 50 missed · 0 false alarms')]
for x0, title, a, seq, foot in panels:
    g.append('<g class="f">' + text(x0, Y0 - 12, f'{title}: {a:.0%} correct', 'h', 'start') + waffle(x0, Y0, seq)
             + text(x0, Y0 + ROWS * P7 + 22, foot, 'sm', 'start') + '</g>')
lg = [('TP', 'caught (TP)'), ('FN', 'missed (FN)'), ('FP', 'false alarm (FP)'), ('TN', 'passed (TN)')]
lx = [24, 168, 312, 482]
g.append(''.join(f'<g class="{CELL[k]}"><rect class="pd" x="{x}" y="14" width="14" height="14" rx="2"/>' + text(x + 20, 26, s, 'pt sm', 'start', ' style="font-weight:700"') + '</g>' for (k, s), x in zip(lg, lx)))
g.append('<g class="f">' + text(320, 304, 'One square per part. Accuracy counts green and teal squares; it barely notices the 50 defects.', 'sm', 'middle') + '</g>')
g.append('</svg>'); out['waffle'] = ''.join(g)
nums['waffle'] = dict(model=acc, lazy=lazy_acc)

# ---- D. precision is a column, recall is a row ----
g = ['<svg class="fig big" viewBox="0 0 640 262" role="img" aria-label="The confusion matrix with the flagged column outlined for precision, 40 of 70 flagged parts are defective, 0.571, and the defective row outlined for recall, 40 of 50 defective parts are flagged, 0.80.">']
mx, my, mw, mh = [128, 240], [56, 128], 108, 66
g.append(text(mx[0] + mw / 2, 30, 'flagged', 'sm', 'middle', ' style="font-weight:700"') + text(mx[1] + mw / 2, 30, 'passed', 'sm', 'middle', ' style="font-weight:700"'))
g.append(f'<g class="{POS}">' + text(104, my[0] + 38, 'defective', 'pt sm', 'end', ' style="font-weight:700"') + '</g>'
         + f'<g class="{NEG}">' + text(104, my[1] + 38, 'OK', 'pt sm', 'end', ' style="font-weight:700"') + '</g>')
for (r, c, k) in [(0, 0, 'TP'), (0, 1, 'FN'), (1, 0, 'FP'), (1, 1, 'TN')]:
    x, y = mx[c], my[r]
    g.append(f'<g class="{CELL[k]}"><rect class="pf" x="{x}" y="{y}" width="{mw}" height="{mh}" rx="8" style="stroke-width:1.4"/>'
             + text(x + mw / 2, y + 34, str(CM[k]), 'pt', 'middle', ' style="font:700 24px var(--mono)"') + text(x + mw / 2, y + 54, k, 'pt h', 'middle', ' style="font-size:13px"') + '</g>')
g.append('<g class="f"><g class="p-purple">'
         f'<rect x="{mx[0] - 6}" y="{my[0] - 12}" width="{mw + 12}" height="{2 * mh + 24}" rx="12" class="ps" style="fill:none;stroke-width:3;stroke-dasharray:7 4"/>'
         + text(mx[0] - 14, my[1] + mh + 34, 'precision: down the flagged column', 'pt sm', 'start', ' style="font-weight:700"') + '</g>'
         + '<g class="p-purple"><rect class="pf" x="376" y="22" width="256" height="104" rx="12" style="stroke-width:1.6"/></g>'
         + text(390, 46, 'Precision: are the alarms right?', 'h', 'start')
         + M(504, 86, r'\(\dfrac{TP}{TP + FP} = \dfrac{40}{40 + 30} = 0.571\)', 'ink', 'middle', 16) + '</g>')
g.append('<g class="f"><g class="p-blue">'
         f'<rect x="{mx[0] - 12}" y="{my[0] - 6}" width="{2 * mw + 30}" height="{mh + 12}" rx="12" class="ps" style="fill:none;stroke-width:3;stroke-dasharray:2 4"/>'
         + text(mx[0] - 14, my[1] + mh + 54, 'recall: along the defective row', 'pt sm', 'start', ' style="font-weight:700"') + '</g>'
         + '<g class="p-blue"><rect class="pf" x="376" y="140" width="256" height="104" rx="12" style="stroke-width:1.6"/></g>'
         + text(390, 164, 'Recall: are the defects found?', 'h', 'start')
         + M(504, 204, r'\(\dfrac{TP}{TP + FN} = \dfrac{40}{40 + 10} = 0.800\)', 'ink', 'middle', 16) + '</g>')
g.append('</svg>'); out['prrc'] = ''.join(g)

# ---- E. F1 in one picture: bands of F1 over (precision, recall), three models, F1 against the plain average ----
PX0, PY0, PS = 74, 18, 250          # plot square: precision 0..1 left to right, recall 0..1 bottom to top
pp = lambda P, R: (PX0 + P * PS, PY0 + (1 - R) * PS)
F1 = lambda P, R: 0 if P + R == 0 else 2 * P * R / (P + R)
g = ['<svg class="fig big" viewBox="0 0 640 322" role="img" aria-label="F1 over all pairs of precision and recall, as bands that are darker where F1 is higher. The bands hug the top right corner. Three models: the inspection system, precision 0.571 and recall 0.80, F1 0.667; flag every part, precision 0.05 and recall 1, F1 0.095; flag one part, precision 1 and recall 0.02, F1 0.039. Bars compare F1 with the plain average for each.">']
g.append(f'<g class="p-teal"><rect class="pf" x="{PX0}" y="{PY0}" width="{PS}" height="{PS}" style="stroke-width:0;fill-opacity:.25"/></g>')
for c, op in [(0.2, .35), (0.4, .5), (0.6, .65), (0.8, .85)]:
    P0 = c / (2 - c); Ps = np.linspace(P0, 1, 60)
    pts = [pp(P, c * P / (2 * P - c)) for P in Ps] + [pp(1, 1)]
    g.append(f'<g class="p-teal"><path class="pf" d="{poly(pts)} z" style="stroke-width:1;fill-opacity:{op}"/></g>')
    lx_, ly_ = pp(P0 + 0.02, 1)
    g.append(text(lx_ + 2, ly_ + 14, f'{c:.1f}', 'sm', 'start', ' style="font-weight:700"'))
g.append(f'<line class="axis" x1="{PX0}" y1="{PY0 + PS}" x2="{PX0 + PS}" y2="{PY0 + PS}"/><line class="axis" x1="{PX0}" y1="{PY0}" x2="{PX0}" y2="{PY0 + PS}"/>')
g.append(text(PX0 + PS / 2, PY0 + PS + 32, 'precision', 'sm', 'middle') + text(PX0, PY0 + PS + 16, '0', 'sm', 'middle') + text(PX0 + PS, PY0 + PS + 16, '1', 'sm', 'middle')
         + text(PX0 - 8, PY0 + PS + 4, '0', 'sm', 'end') + text(PX0 - 8, PY0 + 6, '1', 'sm', 'end')
         + f'<text class="sm" x="{PX0 - 22}" y="{PY0 + PS / 2}" text-anchor="middle" transform="rotate(-90 {PX0 - 22} {PY0 + PS / 2})">recall</text>'
         + text(PX0 + 6, PY0 + 4 + 14 + 18, 'F1 bands', 'sm', 'start', ' style="font-style:italic"'))
models = [('inspection system', 'p-purple', prec, rec), ('flag every part', 'p-orange', 0.05, 1.0), ('flag one part', 'p-gold', 1.0, 0.02)]
nums['f1map'] = []
BX, BWd = 452, 160
g.append(text(BX - 110, 30, 'F1 against the plain average', 'h', 'start'))
for k, (nm, col, P, R) in enumerate(models):
    x, y = pp(P, R); v, av = F1(P, R), (P + R) / 2
    nums['f1map'].append(dict(model=nm, P=round(P, 3), R=round(R, 3), F1=round(v, 3), avg=round(av, 3)))
    yb = 62 + 82 * k
    g.append(f'<g class="f"><g class="{col}"><circle class="pd" cx="{f(x)}" cy="{f(y)}" r="7" style="stroke:var(--surface);stroke-width:2"/>'
             + text(BX - 110, yb, nm, 'pt h', 'start', ' style="font-size:14px"') + '</g>'
             + text(BX - 110, yb + 22, 'average', 'sm', 'start') + text(BX - 110, yb + 44, 'F1', 'sm', 'start')
             + f'<rect x="{BX}" y="{yb + 11}" width="{BWd}" height="14" rx="3" style="fill:var(--sunk);stroke:var(--line)"/>'
             + f'<rect x="{BX}" y="{yb + 11}" width="{f(av * BWd)}" height="14" rx="3" style="fill:var(--ink-2);opacity:.55"/>'
             + f'<rect x="{BX}" y="{yb + 33}" width="{BWd}" height="14" rx="3" style="fill:var(--sunk);stroke:var(--line)"/>'
             + f'<g class="{col}"><rect class="pd" x="{BX}" y="{yb + 33}" width="{f(max(v * BWd, 1.5))}" height="14" rx="3"/></g>'
             + text(BX + BWd + 6, yb + 23, f'{av:.3f}', 'sm', 'start', ' style="font-family:var(--mono)"')
             + text(BX + BWd + 6, yb + 45, f'{v:.3f}', 'sm', 'start', ' style="font-family:var(--mono);font-weight:700"') + '</g>')
g.append('<g class="f">' + text(BX - 110, 314, 'F1 is high only where both precision and recall are high.', 'sm', 'start') + '</g>')
g.append('</svg>'); out['f1map'] = ''.join(g)

# ---- F. ten scores and three thresholds ----
SP = [0.95, 0.90, 0.70, 0.60, 0.30]     # actual positives
SN = [0.80, 0.50, 0.40, 0.20, 0.10]     # actual negatives
def pr_at(t):
    tp = sum(s >= t for s in SP); fp = sum(s >= t for s in SN)
    return tp, fp, tp / (tp + fp), tp / len(SP)
LX0, LW = 70, 520; lxs = lambda s: LX0 + s * LW
g = ['<svg class="fig big" viewBox="0 0 640 172" role="img" aria-label="Ten scores on a line from 0 to 1: five actual positives at 0.30, 0.60, 0.70, 0.90 and 0.95, and five actual negatives at 0.10, 0.20, 0.40, 0.50 and 0.80. A high threshold, 0.85, gives precision 1.00 and recall 0.40; a middle one, 0.55, gives 0.80 and 0.80; a low one, 0.25, gives 0.63 and 1.00.">']
g.append(f'<line class="axis" x1="{LX0}" y1="112" x2="{LX0 + LW}" y2="112"/>')
for s in (0, 0.5, 1): g.append(text(lxs(s), 134, f'{s:g}', 'sm', 'middle'))
g.append(text(lxs(0.5), 160, 'model score', 'sm', 'middle'))
g.append(f'<g class="{POS}">' + ''.join(f'<circle class="pd" cx="{f(lxs(s))}" cy="112" r="8"/>' for s in SP) + text(LX0, 98, 'actual defect', 'pt sm', 'start', ' style="font-weight:700"') + '</g>')
g.append(f'<g class="{NEG}">' + ''.join(f'<circle class="pd" cx="{f(lxs(s))}" cy="112" r="8"/>' for s in SN) + text(LX0, 82, 'actual OK', 'pt sm', 'start', ' style="font-weight:700"') + '</g>')
nums['thr'] = []
for t in (0.85, 0.55, 0.25):
    tp, fp, P, R = pr_at(t); nums['thr'].append(dict(t=t, tp=tp, fp=fp, P=round(P, 3), R=R))
    x = lxs(t)
    g.append(f'<g class="f"><g class="p-slate"><line class="ps" x1="{f(x)}" y1="44" x2="{f(x)}" y2="124" style="stroke-dasharray:5 4;stroke-width:2"/>'
             + arrow(x + 3, 56, x + 30, 56, 'ps', 1.6, 7) + '</g>'
             + text(x, 18, f't = {t}', 'h', 'middle', ' style="font-size:14px"')
             + text(x, 36, f'P {math.floor(P * 100 + 0.5) / 100:.2f} · R {R:.2f}', 'sm', 'middle', ' style="font-family:var(--mono)"') + '</g>')
g.append('</svg>'); out['thr'] = ''.join(g)

# ---- G. TPR and FPR as areas (deck slide 83) ----
D, T = 2.0, 1.0
TPR, FPR = 1 - Phi(T - D), 1 - Phi(T)
nums['rates'] = dict(d=D, t=T, TPR=round(TPR, 3), FPR=round(FPR, 3))
SX0, SXW, SY0, SYH = 40, 560, 196, 150
smin, smax = -3.5, 5.5
sx = lambda s: SX0 + (s - smin) / (smax - smin) * SXW
sy = lambda v: SY0 - v / 0.42 * SYH
ss = np.linspace(smin, smax, 181)
def dens(mu, lo=smin, hi=smax):
    xs = [s for s in ss if lo <= s <= hi]
    if xs[0] > lo: xs = [lo] + xs
    if xs[-1] < hi: xs = xs + [hi]
    return [(sx(s), sy(phi(s - mu))) for s in xs]
g = ['<svg class="fig big" viewBox="0 0 640 336" role="img" aria-label="Score distributions of the actual negatives, centered at 0, and the actual positives, centered at 2, with a threshold at 1. The part of the positive distribution to the right of the threshold is the true positive rate, 0.841. The part of the negative distribution to the right of it is the false positive rate, 0.159.">']
g.append(f'<line class="axis" x1="{SX0}" y1="{SY0}" x2="{SX0 + SXW}" y2="{SY0}"/>' + text(SX0 + SXW, SY0 + 18, 'model score s', 'sm', 'end'))
g.append(f'<g class="{NEG}"><path class="ps" d="{poly(dens(0))}" style="fill:none;stroke-width:2.4"/>' + text(sx(-1.2), sy(0.33), 'actual negatives (y = 0)', 'pt h', 'end', ' style="font-size:14px"') + '</g>')
g.append(f'<g class="{POS}"><path class="ps" d="{poly(dens(D))}" style="fill:none;stroke-width:2.4"/>' + text(sx(3.2), sy(0.33), 'actual positives (y = 1)', 'pt h', 'start', ' style="font-size:14px"') + '</g>')
tX = sx(T)
g.append(f'<g class="p-slate"><line class="ps" x1="{f(tX)}" y1="{f(sy(0.44))}" x2="{f(tX)}" y2="{SY0 + 6}" style="stroke-width:2.2"/></g>' + text(tX, sy(0.44) - 6, 't = 1', 'h', 'middle', ' style="font-size:14px"'))
shp = lambda mu: poly([(tX, SY0)] + dens(mu, T, smax) + [(sx(smax), SY0)]) + ' z'
g.append(f'<g class="f"><g class="{POS}"><path class="pd" d="{shp(D)}" style="opacity:.3"/>'
         + text(sx(2.25), sy(0.12), f'TPR = {TPR:.3f}', 'pt h', 'middle', ' style="font-size:14px"') + '</g>'
         + f'<g class="{POS}"><rect class="pf" x="16" y="226" width="300" height="98" rx="12" style="stroke-width:1.6"/></g>'
         + text(28, 248, 'True positive rate (TPR) = recall', 'h', 'start', ' style="font-size:14px"')
         + M(166, 290, r'\(\dfrac{TP}{TP + FN} = P(\hat y = 1 \mid y = 1)\)', 'ink', 'middle', 15) + '</g>')
g.append(f'<g class="f"><g class="{NEG}"><path class="pd" d="{shp(0)}" style="opacity:.45"/></g>'
         + f'<g class="{NEG}">' + arrow(sx(0.4), sy(0.2), sx(1.35), sy(0.06), 'ps', 1.6, 8) + text(sx(0.3), sy(0.2) - 4, f'FPR = {FPR:.3f}', 'pt h', 'end', ' style="font-size:14px"') + '</g>'
         + f'<g class="{NEG}"><rect class="pf" x="324" y="226" width="300" height="98" rx="12" style="stroke-width:1.6"/></g>'
         + text(336, 248, 'False positive rate (FPR)', 'h', 'start', ' style="font-size:14px"')
         + M(474, 290, r'\(\dfrac{FP}{FP + TN} = P(\hat y = 1 \mid y = 0)\)', 'ink', 'middle', 15) + '</g>')
g.append('<g class="f"><g class="p-slate">' + arrow(tX - 4, SY0 + 16, tX - 84, SY0 + 16, 'ps', 2, 9) + '</g>'
         + text(tX - 92, SY0 + 21, 'lower t: both rates rise', 'sm', 'end', ' style="font-weight:700"') + '</g>')
g.append('</svg>'); out['rates'] = ''.join(g)

# ---- H. reading an ROC curve: three models (deck slide 84) ----
RX0, RY0, RS = 64, 40, 280
rp = lambda F, T_: (RX0 + F * RS, RY0 + (1 - T_) * RS)
ts = np.r_[np.linspace(8, -6, 400)]
def roc_pts(d): return [rp(1 - Phi(t), 1 - Phi(t - d)) for t in ts]
AUC = lambda d: Phi(d / math.sqrt(2))
mods = [(0.5, 'p-gold'), (1.0, 'p-teal'), (2.0, 'p-purple')]
nums['roc3'] = {f'd={d}': round(AUC(d), 3) for d, _ in mods}
g = ['<svg class="fig big" viewBox="0 0 640 360" role="img" aria-label="ROC curves of three models with class separation 0.5, 1 and 2 and areas under the curve 0.638, 0.760 and 0.921. The dashed diagonal is random guessing. The top left corner is the perfect classifier. Curves toward the top left are better, toward the bottom right worse.">']
g.append(f'<rect x="{RX0}" y="{RY0}" width="{RS}" height="{RS}" style="fill:none;stroke:var(--line)"/>')
for v in (0.2, 0.4, 0.6, 0.8):
    a, b = rp(v, 0); g.append(f'<line x1="{f(a)}" y1="{RY0}" x2="{f(a)}" y2="{RY0 + RS}" style="stroke:var(--line);stroke-width:.6"/>')
    a, b = rp(0, v); g.append(f'<line x1="{RX0}" y1="{f(b)}" x2="{RX0 + RS}" y2="{f(b)}" style="stroke:var(--line);stroke-width:.6"/>')
for v in (0, 0.5, 1):
    g.append(text(rp(v, 0)[0], RY0 + RS + 16, f'{v:g}', 'sm', 'middle') + text(RX0 - 6, rp(0, v)[1] + 4, f'{v:g}', 'sm', 'end'))
g.append(text(RX0 + RS / 2, RY0 + RS + 34, 'false positive rate (FPR)', 'sm', 'middle')
         + f'<text class="sm" x="{RX0 - 30}" y="{RY0 + RS / 2}" text-anchor="middle" transform="rotate(-90 {RX0 - 30} {RY0 + RS / 2})">true positive rate (TPR)</text>')
g.append(f'<g class="p-slate"><line class="ps" x1="{RX0}" y1="{RY0 + RS}" x2="{RX0 + RS}" y2="{RY0}" style="stroke-dasharray:6 5;stroke-width:1.8"/></g>')
a, b = rp(0.6, 0.6)
g.append(f'<text class="sm" x="{f(a + 10)}" y="{f(b + 4)}" transform="rotate(-45 {f(a + 10)} {f(b + 4)})" style="font-weight:700">random guessing · AUC 0.5</text>')
g.append('<g class="f">')
for d, col in mods:
    g.append(f'<g class="{col}"><path class="ps" d="{poly(roc_pts(d))}" style="fill:none;stroke-width:2.8"/></g>')
g.append('</g>')
a, b = rp(0, 1); c_, d_ = rp(0, 0); e_, h_ = rp(1, 1)
g.append('<g class="f"><g class="p-green"><circle class="pd" cx="' + f(a) + '" cy="' + f(b) + '" r="7"/>'
         + text(a - 4, b - 14, 'perfect classifier (0, 1)', 'pt h', 'start', ' style="font-size:14px"') + '</g>'
         + f'<circle cx="{f(c_)}" cy="{f(d_)}" r="5" style="fill:var(--ink)"/><circle cx="{f(e_)}" cy="{f(h_)}" r="5" style="fill:var(--ink)"/>'
         + text(c_ + 10, d_ - 10, 't very high: flag nothing', 'sm', 'start') + text(e_ + 10, h_ + 4, 't very low: flag everything', 'sm', 'start') + '</g>')
LX = 384
g.append('<g class="f">' + text(LX, 64, 'Three models', 'h', 'start') + text(LX, 84, 'negatives ~ N(0, 1), positives ~ N(d, 1)', 'sm', 'start'))
for k, (d, col) in enumerate(mods):
    yy = 114 + 32 * k
    g.append(f'<g class="{col}"><line class="ps" x1="{LX}" y1="{yy - 5}" x2="{LX + 30}" y2="{yy - 5}" style="stroke-width:3"/>' + text(LX + 40, yy, f'separation d = {d:g}', 'pt h', 'start', ' style="font-size:14px"') + '</g>'
             + text(624, yy, f'AUC {AUC(d):.3f}', 'sm', 'end', ' style="font-family:var(--mono);font-weight:700"'))
g.append(text(LX, 228, 'Each threshold t gives one point', 'sm', 'start') + text(LX, 246, '(FPR, TPR) on the curve.', 'sm', 'start') + '</g>')
# a small key: better toward the top left, worse toward the bottom right
KX, KY, KS = LX + 6, 268, 64
g.append(f'<g class="f"><rect x="{KX}" y="{KY}" width="{KS}" height="{KS}" style="fill:none;stroke:var(--line)"/>'
         f'<g class="p-slate"><line class="ps" x1="{KX}" y1="{KY + KS}" x2="{KX + KS}" y2="{KY}" style="stroke-dasharray:4 4;stroke-width:1.4"/></g>'
         + '<g class="p-green">' + arrow(KX + KS / 2 - 2, KY + KS / 2 - 2, KX + 8, KY + 8, 'ps', 2.4, 9) + text(KX + KS + 14, KY + 16, 'toward the top left: better', 'pt h', 'start', ' style="font-size:14px"') + '</g>'
         + '<g class="p-orange">' + arrow(KX + KS / 2 + 2, KY + KS / 2 + 2, KX + KS - 8, KY + KS - 8, 'ps', 2.4, 9) + text(KX + KS + 14, KY + KS - 6, 'toward the bottom right: worse', 'pt h', 'start', ' style="font-size:14px"') + '</g></g>')
pt = rp(FPR, TPR)
g.append('<g class="f"><g class="p-purple"><circle cx="' + f(pt[0]) + '" cy="' + f(pt[1]) + '" r="6" style="fill:var(--surface);stroke:var(--pc);stroke-width:2.4"/></g>'
         + text(pt[0] - 10, pt[1] + 4, 't = 1', 'sm', 'end', ' style="font-weight:700"') + '</g>')
g.append('</svg>'); out['roc3'] = ''.join(g)

# ---- I. the ROC staircase of the ten scores ----
allS = sorted([(s, 1) for s in SP] + [(s, 0) for s in SN], reverse=True)
SQ0x, SQ0y, SQ = 250, 15, 190
sp_ = lambda F, T_: (SQ0x + F * SQ, SQ0y + (1 - T_) * SQ)
tp = fp = 0; stair = [sp_(0, 0)]
for s, y in allS:
    if y: tp += 1
    else: fp += 1
    stair.append(sp_(fp / 5, tp / 5))
area = sum(1 for p in SP for q in SN if p > q) / 25
nums['stair'] = dict(auc=area)
g = ['<svg class="fig big" viewBox="0 -8 640 244" role="img" aria-label="ROC curve of the ten scores: a staircase from the bottom left to the top right corner, above the diagonal of random guessing. The shaded area under it is 0.80. The thresholds 0.85, 0.55 and 0.25 are three of its corners.">']
g.append(f'<g class="p-purple"><path class="pf" d="{poly(stair)} L{f(SQ0x + SQ)},{f(SQ0y + SQ)} z" style="stroke-width:0;fill-opacity:.7"/></g>')
g.append(f'<line class="axis" x1="{SQ0x}" y1="{SQ0y + SQ}" x2="{SQ0x + SQ + 6}" y2="{SQ0y + SQ}"/><line class="axis" x1="{SQ0x}" y1="{SQ0y + SQ}" x2="{SQ0x}" y2="{SQ0y - 6}"/>')
g.append(f'<g class="p-slate"><line class="ps" x1="{SQ0x}" y1="{SQ0y + SQ}" x2="{SQ0x + SQ}" y2="{SQ0y}" style="stroke-dasharray:5 4;stroke-width:1.6"/></g>')
g.append(f'<g class="p-purple"><path class="ps" d="{poly(stair)}" style="fill:none;stroke-width:2.8"/></g>')
for t, (anc, dx, dy) in zip((0.85, 0.55, 0.25), [('end', -10, 4), ('end', -10, 0), ('middle', 0, -12)]):
    tp_, fp_, _, _ = pr_at(t); x, y = sp_(fp_ / 5, tp_ / 5)
    g.append(f'<g class="f"><g class="p-slate"><circle class="pd" cx="{f(x)}" cy="{f(y)}" r="6"/></g>' + text(x + dx, y + dy, f't = {t}', 'sm', anc, ' style="font-weight:700"') + '</g>')
g.append(text(SQ0x + SQ * 0.64, SQ0y + SQ * 0.86, f'area = AUC = {area:.2f}', 'h', 'middle'))
g.append(text(SQ0x + SQ / 2, 230, 'false positive rate', 'sm', 'middle') + text(SQ0x - 10, SQ0y + 10, 'TPR', 'sm', 'end')
         + text(SQ0x, SQ0y + SQ + 16, '0', 'sm', 'middle') + text(SQ0x + SQ, SQ0y + SQ + 16, '1', 'sm', 'middle') + text(SQ0x - 8, SQ0y + SQ + 4, '0', 'sm', 'end'))
g.append(f'<g class="{POS}">' + arrow(470, 40, 470, 12, 'ps', 2, 8) + text(480, 32, 'a positive: one step up', 'pt sm', 'start', ' style="font-weight:700"') + '</g>'
         + f'<g class="{NEG}">' + arrow(466, 72, 494, 72, 'ps', 2, 8) + text(502, 76, 'a negative: one step right', 'pt sm', 'start', ' style="font-weight:700"') + '</g>'
         + text(462, 120, 'Read the scores from the', 'sm', 'start') + text(462, 138, 'highest to the lowest.', 'sm', 'start'))
g.append('</svg>'); out['stair'] = ''.join(g)

# ---- J. AUC as an area: perfect, a model, random (deck slide 85) ----
g = ['<svg class="fig big" viewBox="0 0 640 300" role="img" aria-label="Three ROC curves with the area under each shaded. A perfect classifier has area 1. The model with separation 2 has area 0.921. Random guessing, the diagonal, has area 0.5.">']
g.append(M(320, 22, r'\(\text{AUC} = \displaystyle\int_0^1 \text{TPR}\; d(\text{FPR})\)', 'ink', 'middle', 17))
pan = [(28, 'p-green', 'perfect', 1.0, [(0, 0), (0, 1), (1, 1)]),
       (240, 'p-purple', 'a model (d = 2)', AUC(2.0), [(1 - Phi(t), 1 - Phi(t - 2.0)) for t in ts]),
       (452, 'p-slate', 'random guessing', 0.5, [(0, 0), (1, 1)])]
A0y, AS = 66, 164
for x0, col, nm, a, pts in pan:
    q = lambda F, T_: (x0 + F * AS, A0y + (1 - T_) * AS)
    P_ = [q(*p) for p in pts]
    g.append(f'<g class="f"><g class="{col}"><path class="pd" d="{poly(P_)} L{f(x0 + AS)},{f(A0y + AS)} L{f(x0)},{f(A0y + AS)} z" style="opacity:.28"/>'
             f'<path class="ps" d="{poly(P_)}" style="fill:none;stroke-width:2.6"/>'
             + text(x0 + AS * (0.66 if col == 'p-slate' else 0.5), A0y + AS * (0.86 if col == 'p-slate' else 0.72), f'AUC = {a:.3f}' if col == 'p-purple' else f'AUC = {a:.1f}', 'h', 'middle') + '</g>'
             + f'<rect x="{x0}" y="{A0y}" width="{AS}" height="{AS}" style="fill:none;stroke:var(--line)"/>'
             + text(x0 + AS / 2, A0y + AS + 22, nm, 'h', 'middle', ' style="font-size:14px"')
             + text(x0 + AS / 2, A0y + AS + 40, 'FPR →', 'sm', 'middle') + text(x0 - 6, A0y + 12, 'TPR', 'sm', 'end', ' style="font-size:10px"') + '</g>')
g.append('<g class="f">' + text(320, 296, 'Below 0.5: worse than guessing (the scores are upside down).', 'sm', 'middle') + '</g>')
g.append('</svg>'); out['aucp'] = ''.join(g)
# check the area of the d = 2 curve numerically against the closed form
Fs = np.array([1 - Phi(t) for t in ts]); Ts = np.array([1 - Phi(t - 2.0) for t in ts])
num_area = float(np.sum(np.diff(Fs) * (Ts[1:] + Ts[:-1]) / 2))
assert abs(num_area - AUC(2.0)) < 2e-3, num_area
nums['aucp'] = dict(model=round(AUC(2.0), 3), numeric=round(num_area, 4))

# ---- K. AUC as a ranking: 5 positives x 5 negatives = 25 pairs ----
g = ['<svg class="fig big" viewBox="0 0 640 300" role="img" aria-label="A five by five grid that pairs each of the five positive scores with each of the five negative scores. In 20 of the 25 pairs the positive has the higher score, so the area under the curve is 20 over 25, 0.80.">']
GX, GY, GW, GH = 156, 64, 50, 42
spos, sneg = sorted(SP, reverse=True), sorted(SN, reverse=True)
g.append(f'<g class="{NEG}">' + text(GX + 2.5 * GW, 22, 'actual negatives', 'pt h', 'middle', ' style="font-size:14px"') + '</g>')
g.append(f'<g class="{POS}"><text class="pt h" x="{GX - 76}" y="{GY + 2.5 * GH}" text-anchor="middle" transform="rotate(-90 {GX - 76} {GY + 2.5 * GH})" style="font-size:14px">actual positives</text></g>')
for j, s in enumerate(sneg):
    g.append(f'<g class="{NEG}"><circle class="pd" cx="{GX + j * GW + GW / 2}" cy="40" r="6"/></g>' + text(GX + j * GW + GW / 2, 58, f'{s:.2f}', 'sm', 'middle', ' style="font-family:var(--mono)"'))
for i, s in enumerate(spos):
    g.append(f'<g class="{POS}"><circle class="pd" cx="{GX - 54}" cy="{GY + i * GH + GH / 2}" r="6"/></g>' + text(GX - 8, GY + i * GH + GH / 2 + 4, f'{s:.2f}', 'sm', 'end', ' style="font-family:var(--mono)"'))
wins = 0; cells = []
for i, p in enumerate(spos):
    for j, q in enumerate(sneg):
        ok = p > q; wins += ok
        col = 'p-green' if ok else 'p-orange'
        cells.append(f'<g class="{col}"><rect class="pf" x="{GX + j * GW + 2}" y="{GY + i * GH + 2}" width="{GW - 4}" height="{GH - 4}" rx="6" style="stroke-width:1.2"/>'
                     + text(GX + j * GW + GW / 2, GY + i * GH + GH / 2 + 6, '✓' if ok else '✗', 'pt h', 'middle', ' style="font-size:17px"') + '</g>')
g.append('<g class="f">' + ''.join(cells) + '</g>')
assert wins == 20
nums['pairs'] = dict(wins=wins, pairs=25, auc=wins / 25)
RX = 434
g.append('<g class="f"><g class="p-purple"><rect class="pf" x="' + str(RX - 12) + '" y="70" width="210" height="186" rx="12" style="stroke-width:1.6"/></g>'
         + M(RX + 93, 102, r'\(\text{AUC} = P(s^+ > s^-)\)', 'ink', 'middle', 16)
         + text(RX, 140, 'Pick a positive and a', 'sm', 'start') + text(RX, 158, 'negative at random: how often', 'sm', 'start') + text(RX, 176, 'does the positive score higher?', 'sm', 'start')
         + text(RX, 210, f'{wins} of 25 pairs: ✓', 'h', 'start', ' style="font-size:15px"')
         + text(RX, 236, f'AUC = {wins}/25 = {wins / 25:.2f}', 'h', 'start', ' style="font-size:15px;font-family:var(--mono)"') + '</g>')
g.append('<g class="f">' + text(RX - 12, 284, 'the same number as the area under the staircase', 'sm', 'start') + '</g>')
g.append('</svg>'); out['pairs'] = ''.join(g)

# ---- L. precision-recall curves for 50% and 5% positives (separation 2) ----
def pr_curve(pi, d=2.0):
    R, P = [], []
    for t in np.linspace(7, -5, 600):
        r = 1 - Phi(t - d); fpr = 1 - Phi(t); p = pi * r / (pi * r + (1 - pi) * fpr)
        R.append(r); P.append(p)
    return np.array(R), np.array(P)
def bisect(fn, lo, hi):
    for _ in range(80):
        mid = (lo + hi) / 2
        if fn(lo) * fn(mid) <= 0: hi = mid
        else: lo = mid
    return (lo + hi) / 2
t80 = bisect(lambda t: (1 - Phi(t - 2.0)) - 0.8, -5, 7); f80 = 1 - Phi(t80)
pr80 = {pi: pi * 0.8 / (pi * 0.8 + (1 - pi) * f80) for pi in (0.5, 0.05)}
def ap(pi):
    R, P = pr_curve(pi); return float(np.sum(np.diff(R) * (P[1:] + P[:-1]) / 2))
nums['prc'] = dict(prec_at_R80_balanced=round(pr80[0.5], 3), prec_at_R80_rare=round(pr80[0.05], 3), ap_balanced=round(ap(0.5), 3), ap_rare=round(ap(0.05), 3), roc_auc=round(AUC(2.0), 3))
QX0, QY0, QW, QH = 84, 14, 470, 196
qp = lambda R, P: (QX0 + R * QW, QY0 + (1 - P) * QH)
g = ['<svg class="fig big" viewBox="0 0 640 252" role="img" aria-label="Two precision-recall curves for the same model, class separation 2. With 50 percent positives the curve stays near the top; at recall 0.80 the precision is 0.87. With 5 percent positives it drops quickly as recall increases; at recall 0.80 the precision is 0.25. The dashed baselines are the share of positives.">']
g.append(f'<line class="axis" x1="{QX0}" y1="{QY0 + QH}" x2="{QX0 + QW + 6}" y2="{QY0 + QH}"/><line class="axis" x1="{QX0}" y1="{QY0 + QH}" x2="{QX0}" y2="{QY0 - 6}"/>')
for v in (0, 0.5, 1):
    g.append(text(qp(v, 0)[0], QY0 + QH + 16, f'{v:g}', 'sm', 'middle') + text(QX0 - 8, qp(0, v)[1] + 4, f'{v:g}', 'sm', 'end'))
g.append(text(QX0 + QW / 2, QY0 + QH + 36, 'recall', 'sm', 'middle') + f'<text class="sm" x="{QX0 - 36}" y="{QY0 + QH / 2}" text-anchor="middle" transform="rotate(-90 {QX0 - 36} {QY0 + QH / 2})">precision</text>')
for pi, col, lab, ly in [(0.5, 'p-teal', '50% positives', 0), (0.05, 'p-orange', '5% positives', 1)]:
    R, P = pr_curve(pi)
    keep = [qp(r, p) for r, p in zip(R, P) if r > 0.002]
    b0 = qp(0, pi); b1 = qp(1, pi)
    x80, y80 = qp(0.8, pr80[pi])
    grp = (f'<g class="{col}"><line class="ps" x1="{f(b0[0])}" y1="{f(b0[1])}" x2="{f(b1[0])}" y2="{f(b1[1])}" style="stroke-dasharray:5 4;stroke-width:1.4;opacity:.8"/>'
           f'<path class="ps" d="{poly(keep)}" style="fill:none;stroke-width:2.8"/><circle class="pd" cx="{f(x80)}" cy="{f(y80)}" r="6"/></g>')
    lbl = (f'<g class="{col}">' + text(x80 - 12, y80 + 24, f'{lab}: precision {pr80[pi]:.2f} at recall 0.80', 'pt h', 'end', ' style="font-size:14px"') + '</g>')
    g.append(grp + lbl if ly == 0 else '<g class="f">' + grp + lbl + '</g>')
g.append(text(QX0 + 8, qp(0, 0.5)[1] - 6, 'baseline 0.5', 'sm', 'start') + '<g class="f">' + text(QX0 + 8, qp(0, 0.05)[1] - 6, 'baseline 0.05', 'sm', 'start') + '</g>')
g.append(text(QX0 + QW + 12, QY0 + 30, 'same model,', 'sm', 'start') + text(QX0 + QW + 12, QY0 + 48, 'same ROC curve,', 'sm', 'start') + text(QX0 + QW + 12, QY0 + 66, f'AUC {AUC(2.0):.2f}', 'sm', 'start', ' style="font-weight:700"'))
g.append('</svg>'); out['prc'] = ''.join(g)

# ---- M. a three-class confusion matrix (grades A, B, C) ----
C3 = np.array([[72, 6, 2], [5, 9, 1], [2, 1, 2]])
n3 = C3.sum(); acc3 = np.trace(C3) / n3
P3 = np.diag(C3) / C3.sum(0); R3 = np.diag(C3) / C3.sum(1); F3 = 2 * P3 * R3 / (P3 + R3)
w3 = C3.sum(1) / n3
macro, weighted = F3.mean(), float(np.sum(w3 * F3))
nums['multi'] = dict(acc=round(float(acc3), 3), P=[round(v, 3) for v in P3], R=[round(v, 3) for v in R3], F1=[round(v, 3) for v in F3], macro=round(float(macro), 3), weighted=round(weighted, 3))
g = ['<svg class="fig big" viewBox="0 0 640 300" role="img" aria-label="Three by three confusion matrix for grades A, B and C: rows actual, columns predicted. Rows: A 72, 6, 2; B 5, 9, 1; C 2, 1, 2. The shade of a cell is its share of the row. Per-class F1 is 0.906 for A, 0.581 for B and 0.400 for C. Accuracy is 0.83, weighted F1 0.832, macro F1 0.629.">']
HX, HY, HC = 96, 52, 66
G3 = ['A', 'B', 'C']; GC = ['p-blue', 'p-purple', 'p-gold']
g.append(text(HX + 1.5 * HC, 18, 'predicted', 'sm', 'middle', ' style="font-weight:700"') + f'<text class="sm" x="30" y="{HY + 1.5 * HC}" text-anchor="middle" transform="rotate(-90 30 {HY + 1.5 * HC})" style="font-weight:700">actual</text>')
for j in range(3):
    g.append(f'<g class="{GC[j]}">' + text(HX + j * HC + HC / 2, 42, G3[j], 'pt h', 'middle') + text(HX - 10, HY + j * HC + HC / 2 + 5, G3[j], 'pt h', 'end') + '</g>')
for i in range(3):
    for j in range(3):
        share = C3[i, j] / C3[i].sum()
        g.append(f'<g class="p-blue"><rect class="pd" x="{HX + j * HC + 1}" y="{HY + i * HC + 1}" width="{HC - 2}" height="{HC - 2}" rx="4" style="opacity:{f(0.08 + 0.82 * share)}"/></g>'
                 f'<rect x="{HX + j * HC + 1}" y="{HY + i * HC + 1}" width="{HC - 2}" height="{HC - 2}" rx="4" style="fill:none;stroke:var(--line)"/>'
                 + text(HX + j * HC + HC / 2, HY + i * HC + HC / 2 + 7, str(C3[i, j]), '', 'middle',
                        f' style="font:700 20px var(--mono);fill:{"var(--surface)" if share > 0.5 else "var(--ink)"}"'))
g.append(text(HX + 1.5 * HC, HY + 3 * HC + 22, 'shade = share of the row', 'sm', 'middle') + text(HX + 1.5 * HC, HY + 3 * HC + 40, f'diagonal = correct: accuracy {acc3:.2f}', 'sm', 'middle'))
BX3, BW3 = 424, 160
g.append('<g class="f">' + text(BX3 - 90, 30, 'F1 for each class', 'h', 'start'))
for k in range(3):
    yy = 50 + 38 * k
    g.append(f'<g class="{GC[k]}">' + text(BX3 - 90, yy + 17, f'grade {G3[k]}', 'pt h', 'start', ' style="font-size:14px"') + f'<rect class="pd" x="{BX3}" y="{yy + 4}" width="{f(F3[k] * BW3)}" height="18" rx="3"/></g>'
             + text(BX3 + F3[k] * BW3 + 6, yy + 18, f'{F3[k]:.3f}', 'sm', 'start', ' style="font-family:var(--mono);font-weight:700"')
             + text(BX3 - 90, yy + 34, f'{int(C3[k].sum())} parts', 'sm', 'start', ' style="font-size:10px"'))
g.append('</g>')
g.append(f'<line x1="{BX3}" y1="46" x2="{BX3}" y2="166" style="stroke:var(--line)"/>')
for k, (nm, v, col, yy) in enumerate([('weighted F1', weighted, 'p-slate', 200), ('macro F1', macro, 'p-orange', 238)]):
    g.append(f'<g class="f"><g class="{col}">' + text(BX3 - 90, yy + 15, nm, 'pt h', 'start', ' style="font-size:14px"') + f'<rect class="pd" x="{BX3}" y="{yy + 2}" width="{f(v * BW3)}" height="18" rx="3"/></g>'
             + text(BX3 + v * BW3 + 6, yy + 16, f'{v:.3f}', 'sm', 'start', ' style="font-family:var(--mono);font-weight:700"') + '</g>')
g.append('<g class="f">' + text(BX3 - 90, 292, 'Macro: every class counts the same, so rare C pulls it down.', 'sm', 'start') + '</g>')
g.append('</svg>'); out['multimat'] = ''.join(g)

json.dump(out, open('fig44.json', 'w'))
print(json.dumps(nums, indent=1, default=float))
print({k: len(v) for k, v in out.items()})
