"""Section 3.1 figures: the spam example as a histogram, three rows of programming vs. learning,
patterns learned from data, the training loop, and garbage in / garbage out (all numbers computed here).
    cd tools/figures && uv run --no-project --python 3.12 --with numpy==1.26.4 python fig31.py"""
import json
import numpy as np
from svgkit import f, arrow, text, tex as M
out, nums = {}, {}

# ---- the spam data, exactly as in the section's Python cell ----
rng = np.random.default_rng(0)
def mail(n, scale=1.0):
    y = np.arange(n) % 2
    links = np.where(y == 1, rng.normal(5.0, 1.6, n), rng.normal(2.0, 1.3, n))
    return scale * np.abs(links), y
acc = lambda x, y, t: float(np.mean((x > t) == y))
def learn(x, y):
    xs = np.sort(x); c = (xs[:-1] + xs[1:]) / 2
    return float(c[int(np.argmax([acc(x, y, t) for t in c]))])
x_old, y_old = mail(200); x_new, y_new = mail(2000)
t_hand, t_learn = 6.0, learn(x_old, y_old)
a_hand, a_learn = acc(x_new, y_new, t_hand), acc(x_new, y_new, t_learn)
nums.update(t_learn=t_learn, a_hand=a_hand, a_learn=a_learn)

# ---- A. one task, two rules: histogram of 2,000 new messages ----
g = [f'<svg class="fig big" viewBox="0 0 640 272" role="img" aria-label="Histogram of links per 100 words for 2,000 new messages: not-spam messages pile up around 2, spam around 5, with overlap. A dashed line at 6 marks the hand-written rule, right on {round(a_hand*100)} percent of messages; a solid line at {t_learn:.2f} marks the rule learned from 200 labeled messages, right on {round(a_learn*100)} percent.">']
ox, oy, sx = 50, 222, 56            # x axis: 0..10 links
bins = np.arange(0, 10.01, 0.4)
hmax = max(np.histogram(x_new[y_new == k], bins)[0].max() for k in (0, 1)); sy = 136 / hmax
for k, col in [(0, 'p-teal'), (1, 'p-orange')]:
    h, _ = np.histogram(x_new[y_new == k], bins)
    for b, c in zip(bins[:-1], h):
        if c: g.append(f'<g class="{col}"><rect class="pf" x="{f(ox + b * sx + 1)}" y="{f(oy - c * sy)}" width="{f(0.4 * sx - 2)}" height="{f(c * sy)}" style="fill-opacity:.75;stroke-width:1"/></g>')
g.append(f'<line class="axis" x1="{ox}" y1="{oy}" x2="{ox + 10 * sx}" y2="{oy}"/>')
for v in range(0, 11, 2): g.append(text(ox + v * sx, oy + 17, str(v), 'sm', 'middle'))
g.append(text(ox + 5 * sx, oy + 38, 'links per 100 words', '', 'middle'))
g.append('<g class="p-teal">' + text(ox + 1.2 * sx, 78, 'not spam', 'pt h', 'middle') + '</g>')
g.append('<g class="p-orange">' + text(ox + 8.3 * sx, 168, 'spam', 'pt h', 'middle') + '</g>')
g.append(f'<g class="f"><g class="p-slate"><line class="ps" x1="{f(ox + t_hand * sx)}" y1="14" x2="{f(ox + t_hand * sx)}" y2="{oy}" style="stroke-dasharray:7 5;stroke-width:2.6"/>'
         + text(ox + t_hand * sx + 8, 26, 'written by hand: 6', 'pt h') + text(ox + t_hand * sx + 8, 44, f'right on {round(a_hand*100)}% of new mail', 'pt') + '</g></g>')
g.append(f'<g class="f"><g class="p-blue"><line class="ps" x1="{f(ox + t_learn * sx)}" y1="14" x2="{f(ox + t_learn * sx)}" y2="{oy}" style="stroke-width:3.4"/>'
         + text(ox + t_learn * sx - 8, 26, f'learned from 200 examples: {t_learn:.2f}', 'pt h', 'end') + text(ox + t_learn * sx - 8, 44, f'right on {round(a_learn*100)}% of new mail', 'pt', 'end') + '</g></g>')
g.append('</svg>'); out['spamhist'] = ''.join(g)

# ---- B. three rows: programming, learning (training), learning (use) ----
def box(x, y, w, h, col, lab, sub=None, cls='pf'):
    s = f'<g class="{col}"><rect class="{cls}" x="{f(x)}" y="{f(y)}" width="{f(w)}" height="{f(h)}" rx="9"/>'
    if sub: s += text(x + w / 2, y + h / 2 - 3, lab, 'pt h', 'middle') + text(x + w / 2, y + h / 2 + 13, sub, 'sm', 'middle')
    else: s += text(x + w / 2, y + h / 2 + 5, lab, 'pt h', 'middle')
    return s + '</g>'
rows = [('Traditional programming', 'p-slate', ('Rules', 'written by a person'), ('Data', None), ('Program', None), ('Answers', None), ''),
        ('Machine learning: training', 'p-blue', ('Data', None), ('Answers', 'labels'), ('Learning', 'algorithm'), ('Model', 'the rules'), 'f'),
        ('Machine learning: use', 'p-teal', ('New data', None), ('Model', None), ('Program', None), ('Predictions', None), 'f')]
g = ['<svg class="fig big xl" viewBox="0 0 640 330" role="img" aria-label="Three rows. Traditional programming: rules written by a person and data go into a program, answers come out. Machine learning, training: data and their answers go into a learning algorithm, and a model comes out. Machine learning, use: new data and the model go into a program, and predictions come out.">']
for k, (ttl, col, a, b, c, d, fcls) in enumerate(rows):
    y0 = 14 + k * 106
    g.append(f'<g{" class=" + chr(34) + fcls + chr(34) if fcls else ""}>')
    g.append(f'<g class="{col}">' + text(14, y0 + 8, ttl, 'pt h') + '</g>')
    g.append(box(14, y0 + 18, 170, 34, col, *a)); g.append(box(14, y0 + 58, 170, 34, col, *b))
    g.append(f'<g class="p-slate"><path class="ps" d="M184,{y0 + 35} L210,{y0 + 35} L210,{y0 + 75} L184,{y0 + 75}" style="stroke-width:1.8"/></g>')
    g.append('<g class="p-slate">' + arrow(210, y0 + 55, 262, y0 + 55, 'ps', 1.8) + '</g>')
    g.append(box(264, y0 + 30, 150, 50, col, *c, cls='pd' if False else 'pf'))
    g.append('<g class="p-slate">' + arrow(414, y0 + 55, 466, y0 + 55, 'ps', 1.8) + '</g>')
    hi = k == 1
    g.append(f'<g class="{col}"><rect class="{"pd" if hi else "pf"}" x="468" y="{y0 + 30}" width="158" height="50" rx="9" style="stroke-width:2.4"/>'
             + (f'<text x="547" y="{y0 + 52}" text-anchor="middle" style="fill:var(--surface);font:700 15px var(--ui)">{d[0]}</text><text x="547" y="{y0 + 68}" text-anchor="middle" style="fill:var(--surface);font:500 11px var(--ui)">{d[1]}</text>'
                if hi else text(547, y0 + 60, d[0], 'pt h', 'middle')) + '</g>')
    g.append('</g>')
g.append('</svg>'); out['flip3'] = ''.join(g)

# ---- C. patterns learned from examples: pixels, signals, text ----
g = ['<svg class="fig big" viewBox="0 0 640 260" role="img" aria-label="Three examples of patterns learned from data. Pixels of a handwritten digit go into a learned model, which outputs the digit 7. A vibration signal goes in, the output is worn bearing. A product review goes in, the output is positive.">']
digit = ["0000000", "1111110", "0000010", "0000100", "0001000", "0010000", "0010000"]
rowsC = [('p-blue', 'pixels', 'the digit 7'), ('p-teal', 'a vibration signal', 'worn bearing'), ('p-purple', 'a review', 'positive')]
for k, (col, src, lab) in enumerate(rowsC):
    y0 = 12 + k * 84
    g.append(f'<g class="f"><g class="{col}"><rect class="pf" x="10" y="{y0}" width="200" height="68" rx="10" style="stroke-width:1.2"/>')
    if k == 0:
        for r, row in enumerate(digit):
            for c, ch in enumerate(row):
                g.append(f'<rect class="{"pd" if ch == "1" else "pf"}" x="{24 + c * 8.5}" y="{y0 + 5 + r * 8.5}" width="7.5" height="7.5" style="stroke-width:.6"/>')
    elif k == 1:
        ts = np.linspace(0, 1, 120)
        sig = np.sin(2 * np.pi * 7 * ts) * (0.55 + 0.45 * (np.sin(2 * np.pi * 31 * ts) > 0.6)) + 0.25 * np.sin(2 * np.pi * 23 * ts)
        pts = ' '.join(f'{f(22 + 82 * t)},{f(y0 + 34 - 22 * s / 1.3)}' for t, s in zip(ts, sig))
        g.append(f'<polyline class="ps" points="{pts}" style="stroke-width:1.6"/>')
    else:
        g.append(f'<text x="22" y="{y0 + 30}" style="font:italic 13px var(--read);fill:var(--ink)">"Great battery,</text><text x="22" y="{y0 + 48}" style="font:italic 13px var(--read);fill:var(--ink)">fast delivery."</text>')
    g.append(text(160, y0 + 39, src, 'pt sm', 'middle') if k != 2 else text(165, y0 + 39, src, 'pt sm', 'middle'))
    g.append('</g><g class="p-slate">' + arrow(212, y0 + 34, 262, y0 + 34, 'ps', 1.8) + '</g>')
    g.append(f'<g class="p-slate"><rect class="pf" x="264" y="{y0 + 10}" width="132" height="48" rx="9"/>' + text(330, y0 + 31, 'learned model', 'pt h', 'middle') + text(330, y0 + 47, 'fitted to examples', 'sm', 'middle') + '</g>')
    g.append('<g class="p-slate">' + arrow(396, y0 + 34, 446, y0 + 34, 'ps', 1.8) + '</g>')
    g.append(f'<g class="{col}"><rect class="pd" x="448" y="{y0 + 12}" width="182" height="44" rx="22"/><text x="539" y="{y0 + 39}" text-anchor="middle" style="fill:var(--surface);font:700 15px var(--ui)">{lab}</text></g></g>')
g.append('</svg>'); out['patterns'] = ''.join(g)

# ---- D. the training loop: data, model, loss, update ----
g = ['<svg class="fig big" viewBox="0 0 640 236" role="img" aria-label="The training loop. Inputs x go into the model f with parameters theta, which makes predictions y hat. The loss L compares the predictions with the labels y and gives one number. An update changes theta to make the loss smaller, and the loop repeats.">']
g.append('<g class="f"><g class="p-maroon"><path class="ps" d="M525,112 C525,30 275,22 275,64" style="stroke-width:2.6;stroke-dasharray:7 5"/>'
         '<path class="pd" d="M275,72 L268,58 L282,58 z"/>' + text(400, 20, 'update the parameters to make the loss smaller, and repeat', 'pt h', 'middle') + '</g></g>')
g.append(box(10, 74, 130, 50, 'p-blue', 'Data', 'inputs x'))
g.append(box(10, 176, 130, 50, 'p-blue', 'Labels', 'correct outputs y'))
g.append(box(200, 74, 150, 50, 'p-teal', 'Model', 'parameters θ'))
g.append(box(440, 112, 170, 60, 'p-gold', 'Loss', 'one number: how wrong'))
g.append('<g class="p-slate">' + arrow(140, 99, 198, 99, 'ps', 2) + arrow(350, 99, 446, 122, 'ps', 2) + arrow(140, 201, 446, 164, 'ps', 2) + '</g>')
g.append(M(398, 98, r'\(\hat y = f_\theta(x)\)', 'sm', 'middle'))
g.append(M(300, 200, r'\(y\)', 'sm', 'middle'))
g.append('</svg>'); out['loop'] = ''.join(g)

# ---- E. garbage in, garbage out: what wrong labels do ----
r = np.random.default_rng(1)
y_flip = np.where(r.random(200) < 0.3, 1 - y_old, y_old)
y_bias = np.where((y_old == 1) & (x_old > 6), 1, 0)            # the labeler only marks spam with more than 6 links
cases = [('Correct labels', 'p-teal', y_old), ('30% of labels flipped at random', 'p-gold', y_flip), ('Biased labeler: spam only if more than 6 links', 'p-rose', y_bias)]
g = ['<svg class="fig big" viewBox="0 0 640 220" role="img" aria-label="Accuracy on 2,000 new messages of the threshold learned from 200 messages with three kinds of labels. Correct labels: ']
res = []
for name, col, yy in cases:
    t = learn(x_old, yy); a = acc(x_new, y_new, t); res.append((name, col, t, a)); nums['gigo:' + name] = (t, a)
g[0] += '; '.join(f'{n}: threshold {t:.2f}, {a*100:.1f} percent' for n, _, t, a in res) + '. Random label noise barely hurts; a biased labeler is copied exactly.">'
for k, (name, col, t, a) in enumerate(res):
    y0 = 20 + k * 66; w = a * 400
    g.append(f'<g class="f"><g class="{col}">' + text(10, y0 + 12, name, 'pt h') + f'<rect class="pd" x="10" y="{y0 + 20}" width="{f(w)}" height="28" rx="5" style="opacity:.9"/>'
             + f'<text x="{f(18 + w)}" y="{y0 + 40}" style="fill:var(--ink);font:700 15px var(--ui)">{a*100:.1f}%</text>' + text(500, y0 + 40, f'learned threshold {t:.2f}', 'sm') + '</g></g>')
g.append('<line class="axis" x1="10" y1="16" x2="10" y2="214"/>')
g.append('</svg>'); out['gigo'] = ''.join(g)


# ---- F. a spam filter is a classifier (after the instructor's deck, slide 34) ----
def envelope(x, y, col, spam):
    s = f'<g class="{col}"><rect class="pf" x="{x}" y="{y}" width="64" height="42" rx="5" style="stroke-width:2"/><path class="ps" d="M{x},{y + 2} L{x + 32},{y + 24} L{x + 64},{y + 2}" style="stroke-width:2"/>'
    if spam: s += f'<rect class="pd" x="{x + 12}" y="{y + 26}" width="40" height="13" rx="3"/><text x="{x + 32}" y="{y + 36}" text-anchor="middle" style="fill:var(--surface);font:700 9.5px var(--ui)">SPAM</text>'
    return s + '</g>'
g = ['<svg class="fig big" viewBox="0 0 640 236" role="img" aria-label="Three incoming messages, two of them spam, go into a classifier that reads features such as links per 100 words, the sender and the formatting. Good messages go to the inbox; spam goes to the spam folder.">']
for k, sp in enumerate([True, False, True]):
    g.append(envelope(14, 22 + k * 66, 'p-orange' if sp else 'p-teal', sp))
    g.append('<g class="p-slate">' + arrow(80, 43 + k * 66, 188, 118, 'ps', 1.8) + '</g>')
g.append('<g class="p-blue"><rect class="pd" x="192" y="78" width="150" height="80" rx="12"/><text x="267" y="112" text-anchor="middle" style="fill:var(--surface);font:700 16px var(--ui)">classifier</text><text x="267" y="132" text-anchor="middle" style="fill:var(--surface);font:500 11.5px var(--ui)">spam or not spam?</text></g>')
g.append(text(267, 182, 'reads features: links per 100 words,', 'sm', 'middle') + text(267, 197, 'sender, formatting', 'sm', 'middle'))
g.append('<g class="p-slate">' + arrow(342, 104, 430, 62, 'ps', 1.8) + arrow(342, 132, 430, 174, 'ps', 1.8) + '</g>')
for k, (lab, col, sp) in enumerate([('inbox', 'p-teal', False), ('spam folder', 'p-orange', True)]):
    y0 = 20 + k * 112
    g.append(f'<g class="{col}"><rect class="pf" x="434" y="{y0}" width="196" height="88" rx="10" style="stroke-width:2"/>' + text(532, y0 + 18, lab, 'pt h', 'middle') + '</g>')
    for j in range(3):
        g.append(envelope(446 + j * 61, y0 + 30, col, sp).replace('width="64" height="42"', 'width="54" height="36"').replace(f'L{446 + j * 61 + 32},{y0 + 30 + 24} L{446 + j * 61 + 64}', f'L{446 + j * 61 + 27},{y0 + 30 + 20} L{446 + j * 61 + 54}'))
g.append('</svg>'); out['classifier'] = ''.join(g)

# ---- G. the section opener's hub: data, algorithm, model, prediction ----
# labels sit above the circles, so the dashed loop back from prediction to data runs below them, clear of all text
g = ['<svg class="fig" viewBox="0 0 640 176" role="img" aria-label="A cycle: data feed a learning algorithm, which produces a model, which makes predictions; new data and outcomes feed back to the data.">']
steps = [('data', 'docs', 'p-blue'), ('algorithm', 'gear', 'p-teal'), ('model', 'net', 'p-gold'), ('prediction', 'target', 'p-purple')]
import sys as _sys
_sys.path.insert(0, '.'); from units import IC
CY = 74
for k, (lab, icn, col) in enumerate(steps):
    cx = 80 + k * 160
    g.append(f'<g class="{col}">' + text(cx, 20, lab, 'pt h', 'middle') + f'<circle class="pf" cx="{cx}" cy="{CY}" r="40" style="stroke-width:2.4"/>'
             f'<g transform="translate({cx - 18},{CY - 18}) scale(1.5)" style="fill:none;stroke:var(--pc);stroke-width:1.7;stroke-linecap:round;stroke-linejoin:round">{IC[icn]}</g></g>')
    if k < 3: g.append('<g class="p-slate">' + arrow(cx + 44, CY, cx + 114, CY, 'ps', 2) + '</g>')
g.append(f'<g class="p-slate"><path class="ps" d="M560,{CY + 42} C560,{CY + 92} 80,{CY + 92} 80,{CY + 52}" style="stroke-dasharray:6 4;stroke-width:1.8"/>'
         f'<path class="pd" d="M80,{CY + 42} L75,{CY + 53} L85,{CY + 53} z"/></g>')
g.append(text(320, CY + 98, 'new data and outcomes', 'sm', 'middle'))
g.append('</svg>'); out['hub'] = ''.join(g)

# ---- H. curve fitting: polynomials of degree 0 to 3 on the same points (after deck slide 5) ----
# four small panels, one fit each, so no two curves overlap
r2 = np.random.default_rng(3)
xd = np.linspace(0.5, 4.5, 9); yd = 1.2 + 0.35 * xd ** 1.6 + r2.normal(0, 0.35, xd.size)
cols = ['p-slate', 'p-orange', 'p-teal', 'p-purple']; names = ['a constant', 'a line', 'a parabola', 'a cubic']; desc = []
g = ['<svg class="fig big" viewBox="0 0 640 230" role="img" aria-label="Four small panels with the same nine data points, fitted by least squares with a polynomial of degree 0, 1, 2 and 3. ']
PW, PH, GAP, TOP = 146, 140, 18, 40
xs = np.linspace(0.3, 4.7, 90)
for d, col in enumerate(cols):
    x0 = 6 + d * (PW + GAP); X = lambda v: x0 + v / 5 * PW; Yv = lambda v: TOP + PH - v / 6 * PH
    c = np.polyfit(xd, yd, d); mse = float(np.mean((np.polyval(c, xd) - yd) ** 2)); nums[f'deg{d}'] = mse
    desc.append(f'degree {d}: training error {mse:.3f}')
    g.append(f'<g class="{col}">' + text(x0 + PW / 2, 16, f'degree {d}', 'pt h', 'middle') + text(x0 + PW / 2, 32, names[d], 'sm', 'middle') + '</g>')
    g.append(f'<rect x="{x0}" y="{TOP}" width="{PW}" height="{PH}" rx="6" style="fill:var(--surface);stroke:var(--line)"/>')
    pts = ' '.join(f'{f(X(a))},{f(Yv(b))}' for a, b in zip(xs, np.polyval(c, xs)) if 0 <= b <= 6)
    g.append(f'<g class="{col}"><polyline class="ps" points="{pts}" style="stroke-width:3"/></g>')
    g.append('<g class="p-blue">' + ''.join(f'<circle class="pd" cx="{f(X(a))}" cy="{f(Yv(b))}" r="4"/>' for a, b in zip(xd, yd)) + '</g>')
    g.append(f'<g class="{col}">' + text(x0 + PW / 2, TOP + PH + 24, 'training error', 'sm', 'middle') + text(x0 + PW / 2, TOP + PH + 44, f'{mse:.3f}', 'pt h', 'middle') + '</g>')
g[0] += '; '.join(desc) + '. Each higher degree fits the points a little better.">'
g.append('</svg>'); out['degrees'] = ''.join(g)

# ---- I. statistics, optimization, computing: machine learning in the middle (Venn, after deck slide 12) ----
# each label sits in its own circle's exclusive region; widths are checked against the circle edges below
g = ['<svg class="fig big" viewBox="130 4 380 322" role="img" aria-label="A Venn diagram of three overlapping circles: statistics (models of data and uncertainty), optimization (finding the best parameters) and computing (data and hardware at scale). Machine learning sits where all three overlap.">']
R = 104
C = [(250, 118, 'p-purple', 'Statistics', 'models of data', 'and uncertainty', 212, 92), (390, 118, 'p-orange', 'Optimization', 'finds the best', 'parameters', 428, 92), (320, 214, 'p-green', 'Computing', 'data and hardware', 'at scale', 320, 256)]
import math
for cx, cy, col, *_ in C:
    g.append(f'<g class="{col}"><circle class="pf" cx="{cx}" cy="{cy}" r="{R}" style="fill-opacity:.5;stroke-width:2.4"/></g>')
for cx, cy, col, t1, t2, t3, lx, ly in C:
    for k, (t, w_ch, dy) in enumerate([(t1, 8.6, 0), (t2, 6.6, 18), (t3, 6.6, 34)]):
        half = len(t) * w_ch / 2 + 3
        for (ox, oy, *_r) in C:   # inside its own circle, outside the other two (except the centre label)
            yy = ly + dy - 5
            if (ox, oy) == (cx, cy):
                assert (lx - half - ox) ** 2 + (yy - oy) ** 2 < R ** 2 and (lx + half - ox) ** 2 + (yy - oy) ** 2 < R ** 2, (t, 'leaves its circle')
    g.append(f'<g class="{col}">' + text(lx, ly, t1, 'pt h', 'middle') + text(lx, ly + 18, t2, 'sm', 'middle') + text(lx, ly + 34, t3, 'sm', 'middle') + '</g>')
g.append('<g class="p-blue"><rect class="pd" x="270" y="132" width="100" height="40" rx="20"/><text x="320" y="149" text-anchor="middle" style="fill:var(--surface);font:700 13px var(--ui)">machine</text><text x="320" y="165" text-anchor="middle" style="fill:var(--surface);font:700 13px var(--ui)">learning</text></g>')
g.append('</svg>'); out['venn'] = ''.join(g)

json.dump(out, open('fig31.json', 'w'), indent=1)
for k, v in nums.items(): print(k, v)
