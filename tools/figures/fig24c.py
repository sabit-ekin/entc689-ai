"""Section 2.4 overview: a mind map. The section in the center, five parts around it, each with a mini picture,
labeled branches, and entries that carry data-unit ids (the app fills in the subsection numbers and links them)."""
import json, math
from svgkit import f, text, tex as M

def item(x, y, uid, label, fs=13.5):
    return (f'<foreignObject x="{f(x)}" y="{f(y - fs * 1.05)}" width="200" height="{f(fs * 2.1)}">'
            f'<div xmlns="http://www.w3.org/1999/xhtml" class="fo ink" style="font-size:{fs}px;text-align:left;font-weight:500">'
            f'<span data-unit="{uid}"><span class="secno"></span>{label}</span></div></foreignObject>')
def poly(pts): return ' '.join(f'{f(a)},{f(b)}' for a, b in pts)

# mini pictures, drawn in a 56 x 36 box at (x, y), in the part's color
def pic_rv(x, y):
    bars = ''.join(f'<rect class="pf" x="{x + 2 + i * 6}" y="{y + 36 - h}" width="4.5" height="{h}"/>' for i, h in enumerate([10, 18, 26, 18, 10]))
    bell = poly([(x + 32 + t * 24 / 40, y + 36 - 30 * math.exp(-((t - 20) / 7) ** 2)) for t in range(41)])
    return bars + f'<polyline class="ps" points="{bell}" style="stroke-width:2"/>'
def pic_sum(x, y):
    bars = ''.join(f'<rect class="pf" x="{x + 4 + i * 8.5}" y="{y + 14}" width="6" height="22"/>' for i in range(6))
    return bars + f'<line class="ps" x1="{x + 28}" y1="{y + 2}" x2="{x + 28}" y2="{y + 36}" stroke-dasharray="3 2" style="stroke:var(--p-orange);stroke-width:2"/>'
def pic_two(x, y):
    return (f'<rect class="pf" x="{x + 4}" y="{y + 2}" width="48" height="34" style="fill:none"/>'
            f'<rect class="pd" x="{x + 4}" y="{y + 9}" width="17" height="27" style="opacity:.85"/>'
            f'<rect class="pd" x="{x + 21}" y="{y + 32}" width="31" height="4" style="opacity:.85"/>'
            f'<line class="ps" x1="{x + 21}" y1="{y + 2}" x2="{x + 21}" y2="{y + 36}" style="stroke-width:1.2"/>')
def pic_dist(x, y):
    pts = [(x + 2 + t * 52 / 60, y + 36 - 32 * math.exp(-((t - 30) / 10) ** 2)) for t in range(61)]
    return f'<polygon class="pf" points="{poly([(x + 2, y + 36)] + pts + [(x + 54, y + 36)])}"/>'
def pic_avg(x, y):
    import random; r = random.Random(3); s = 0; pts = []
    for n in range(1, 41):
        s += 1 + r.randint(0, 5); pts.append((x + 2 + (n - 1) * 52 / 39, y + 18 - (s / n - 3.5) * 9))
    return (f'<line class="ps" x1="{x + 2}" y1="{y + 18}" x2="{x + 54}" y2="{y + 18}" stroke-dasharray="3 2" style="stroke-width:1.2;opacity:.7"/>'
            f'<polyline class="ps" points="{poly(pts)}" style="stroke-width:2"/>')

C = (320, 226)
parts = [  # x, y, w, h, color, title, picture, branch end, label position, branch label, entries
    (196, 2, 248, 80, 'p-purple', 'Random variables', pic_rv, (320, 82), (320, 134), 'start here', [('c02-s04-rv', 'Mass, density')]),
    (6, 94, 200, 124, 'p-teal', 'Summaries', pic_sum, (206, 156), (264, 164), 'summarize it', [('c02-s04-exp', r'Expectation \(\mathbb{E}[X]\)'), ('c02-s04-spread', r'Spread \(\sigma^2\)'), ('c02-s04-cov', 'Covariance')]),
    (434, 94, 200, 124, 'p-blue', 'Two variables', pic_two, (434, 156), (376, 164), 'two at once', [('c02-s04-joint', 'Joint, conditional'), ('c02-s04-indep', 'Independent or not'), ('c02-s04-bayes', "Bayes' rule")]),
    (6, 252, 200, 146, 'p-orange', 'Distributions', pic_dist, (206, 306), (264, 290), 'name its shape', [('c02-s04-dists', 'Five you will meet'), ('c02-s04-normal', 'Normal 68–95–99.7'), ('c02-s04-galton', 'Peg board'), ('c02-s04-sim1', 'Sample from them')]),
    (434, 252, 200, 124, 'p-gold', 'Averages', pic_avg, (434, 306), (376, 290), 'average many', [('c02-s04-lln', 'Trust an average'), ('c02-s04-run', 'Watch one settle'), ('c02-s04-sim2', 'Sample means')]),
]
g = ['<svg class="fig big xl secmap" viewBox="0 0 640 400" role="img" aria-label="Mind map of Section 2.4, Probability. Start here: random variables. Summarize it: expectation, spread, covariance. Two at once: joint and conditional probability, independence, Bayes rule. Name its shape: five common distributions, the normal 68-95-99.7 rule, the peg board, sampling. Average many: why averages can be trusted, a running average, sample means.">']
# one reveal step per part on slides: its branch, label and box together; the center stays visible from the start
for x, y, w, h, col, title, pic, end, lab, blabel, items in parts:
    g.append('<g class="f">')
    g.append(f'<g class="{col}"><line class="ps" x1="{C[0]}" y1="{C[1]}" x2="{end[0]}" y2="{end[1]}" style="stroke-width:2.6;opacity:.8"/></g>')
    g.append(f'<g class="{col}"><foreignObject x="{f(lab[0] - 70)}" y="{f(lab[1] - 11)}" width="140" height="22"><div xmlns="http://www.w3.org/1999/xhtml" class="fo pt" style="font-size:12.5px;text-align:center;line-height:22px"><span style="background:var(--surface);padding:1px 7px;border-radius:10px;border:1px solid currentColor">{blabel}</span></div></foreignObject></g>')
    g.append(f'<g class="{col}"><rect class="pf" x="{x}" y="{y}" width="{w}" height="{h}" rx="12" style="stroke-width:2"/>{M(x + 12, y + 24, title, "pt h", fs=16)}'
             f'<g transform="translate({x + w - 72},{y + 5}) scale(1.1)">{pic(0, 0)}</g></g>')
    for i, (uid, lab_) in enumerate(items):
        g.append(f'<g class="{col}">{item(x + 12, y + 62 + i * 23, uid, lab_)}</g>')
    g.append('</g>')
g.append(f'<g class="p-maroon"><ellipse class="pf" cx="{C[0]}" cy="{C[1]}" rx="74" ry="40" style="stroke-width:2.4"/>{M(C[0], C[1] - 4, "2.4", "pt h", "middle", fs=16)}{M(C[0], C[1] + 17, "Probability", "pt h", "middle", fs=16)}</g>')
g.append('</svg>')
json.dump({'map': ''.join(g)}, open('fig24c.json', 'w')); print('ok')
