"""Section overview mind maps ("The section at a glance"), one per section, inserted right after the section head.

    cd tools/figures && python3 secmaps.py            # all sections in secmap_specs.SPECS
    cd tools/figures && python3 secmaps.py ch04       # only files whose path contains 'ch04'

Each map: the section number and short name in the center, four or five parts around it, each part a colored box
with a title, a mini picture (from PICS below), a labeled branch, and entries that carry data-unit ids. The app
fills in each entry's subsection number and makes it a link (linkMaps in app.js). On slides the center shows first,
then each click adds one part (class "f").

The script checks that every entry id exists in its file, that labels fit their length budgets and that boxes fit
the 640 x 400 view box. Re-running it replaces the map unit (data-id ending in -glance); it never adds a second one.
"""
import html, json, math, os, random, re, sys
from svgkit import f, tex as M
from secmap_specs import SPECS

ROOT = os.path.join(os.path.dirname(__file__), '..', '..', 'site')

# ---------------------------------------------------------------- mini pictures, each in a 56 x 36 box at (x, y)
def poly(pts): return ' '.join(f'{f(a)},{f(b)}' for a, b in pts)
def L(x1, y1, x2, y2, w=2, extra=''): return f'<line class="ps" x1="{f(x1)}" y1="{f(y1)}" x2="{f(x2)}" y2="{f(y2)}" style="stroke-width:{w}{extra}"/>'
def C(cx, cy, r, cls='pd', extra=''): return f'<circle class="{cls}" cx="{f(cx)}" cy="{f(cy)}" r="{f(r)}"{extra}/>'
def R(x, y, w, h, cls='pf', extra=''): return f'<rect class="{cls}" x="{f(x)}" y="{f(y)}" width="{f(w)}" height="{f(h)}"{extra}/>'
def PL(pts, w=2, extra=''): return f'<polyline class="ps" points="{poly(pts)}" style="stroke-width:{w};fill:none{extra}"/>'
def PG(pts, cls='pf'): return f'<polygon class="{cls}" points="{poly(pts)}"/>'
def P(d, cls='ps', w=2): return f'<path class="{cls}" d="{d}" style="stroke-width:{w}"/>'
def gauss(t, m, s): return math.exp(-((t - m) / s) ** 2)
DASH = ';stroke-dasharray:3 2'

def pic_bars(x, y): return ''.join(R(x + 3 + i * 10.5, y + 36 - h, 7.5, h) for i, h in enumerate([12, 22, 32, 18, 26]))
def pic_bell(x, y):
    pts = [(x + 2 + t * 52 / 60, y + 36 - 32 * gauss(t, 30, 10)) for t in range(61)]
    return PG([(x + 2, y + 36)] + pts + [(x + 54, y + 36)])
def pic_rv(x, y):
    bars = ''.join(R(x + 2 + i * 6, y + 36 - h, 4.5, h) for i, h in enumerate([10, 18, 26, 18, 10]))
    return bars + PL([(x + 32 + t * 24 / 40, y + 36 - 30 * gauss(t, 20, 7)) for t in range(41)])
def pic_sum(x, y):
    return ''.join(R(x + 4 + i * 8.5, y + 14, 6, 22) for i in range(6)) + L(x + 28, y + 2, x + 28, y + 36, 2, ';stroke:var(--p-orange)' + DASH)
def pic_two(x, y):
    return (R(x + 4, y + 2, 48, 34, 'pf', ' style="fill:none"') + R(x + 4, y + 9, 17, 27, 'pd', ' style="opacity:.85"')
            + R(x + 21, y + 32, 31, 4, 'pd', ' style="opacity:.85"') + L(x + 21, y + 2, x + 21, y + 36, 1.2))
def pic_avg(x, y):
    r = random.Random(3); s = 0; pts = []
    for n in range(1, 41):
        s += 1 + r.randint(0, 5); pts.append((x + 2 + (n - 1) * 52 / 39, y + 18 - (s / n - 3.5) * 9))
    return L(x + 2, y + 18, x + 54, y + 18, 1.2, DASH + ';opacity:.7') + PL(pts)
def pic_scatter(x, y):
    r = random.Random(5); pts = ''
    for i in range(9):
        u = 4 + i * 6; pts += C(x + u, y + 32 - u * 0.5 + r.uniform(-5, 5), 2.2)
    return pts + L(x + 2, y + 33, x + 54, y + 6, 2)
def pic_descent(x, y):   # a bowl (loss) with steps rolling down to the bottom
    def fy(t): return y + 4 + 30 * (1 - ((t - 20) / 20) ** 2)
    return PL([(x + 2 + t * 52 / 40, fy(t)) for t in range(41)]) + ''.join(C(x + 2 + t * 52 / 40, fy(t), 2.6) for t in [3, 9, 14, 18, 20])
def pic_net(x, y):
    cols = [[8, 18, 28], [5, 14, 23, 32], [12, 24]]; xs = [6, 28, 50]; out = ''
    for a in range(2):
        for ya in cols[a]:
            for yb in cols[a + 1]: out += L(x + xs[a], y + ya, x + xs[a + 1], y + yb, 0.8, ';opacity:.6')
    return out + ''.join(C(x + xs[i], y + yy, 3.2) for i in range(3) for yy in cols[i])
def pic_neuron(x, y):
    out = ''.join(L(x + 6, y + yy, x + 30, y + 18, 1.4) + C(x + 6, y + yy, 3) for yy in (6, 18, 30))
    return out + C(x + 30, y + 18, 8, 'pf', ' style="stroke-width:2"') + L(x + 38, y + 18, x + 52, y + 18, 2) + PG([(x + 54, y + 18), (x + 48, y + 14), (x + 48, y + 22)], 'pd')
def pic_tree(x, y):
    nodes = [(28, 5), (14, 19), (42, 19), (6, 32), (22, 32), (36, 32), (50, 32)]
    edges = [(0, 1), (0, 2), (1, 3), (1, 4), (2, 5), (2, 6)]
    return ''.join(L(x + nodes[a][0], y + nodes[a][1], x + nodes[b][0], y + nodes[b][1], 1.5) for a, b in edges) + ''.join(C(x + u, y + v, 3.6 if v < 30 else 3) for u, v in nodes)
def pic_grid(x, y):
    out = ''.join(R(x + 12 + i * 11, y + 3 + j * 11, 9, 9, 'pf') for i in range(3) for j in range(3))
    return out + PL([(x + 9, y + 2), (x + 6, y + 2), (x + 6, y + 34), (x + 9, y + 34)]) + PL([(x + 47, y + 2), (x + 50, y + 2), (x + 50, y + 34), (x + 47, y + 34)])
def pic_clusters(x, y):
    r = random.Random(7); out = ''
    for (cx, cy), op in zip([(12, 10), (42, 12), (26, 28)], ('1', '.6', '.35')):
        for _ in range(6): out += C(x + cx + r.uniform(-7, 7), y + cy + r.uniform(-5, 5), 2.2, 'pd', f' style="opacity:{op}"')
    return out
def pic_vectors(x, y):
    def arr(x2, y2):
        dx, dy = x2 - 6, y2 - 32; Ln = math.hypot(dx, dy); ux, uy = dx / Ln, dy / Ln
        bx, by = x2 - ux * 7, y2 - uy * 7
        return L(x + 6, y + 32, x + bx, y + by, 2.2) + PG([(x + x2, y + y2), (x + bx - uy * 3.5, y + by + ux * 3.5), (x + bx + uy * 3.5, y + by - ux * 3.5)], 'pd')
    return arr(50, 22) + arr(22, 3) + L(x + 4, y + 32, x + 54, y + 32, 1, ';opacity:.5')
def pic_sigmoid(x, y):
    return L(x + 2, y + 34, x + 54, y + 34, 1, ';opacity:.5') + PL([(x + 2 + t * 52 / 40, y + 34 - 30 / (1 + math.exp(-(t - 20) / 3.5))) for t in range(41)])
def pic_timeline(x, y):
    return L(x + 2, y + 20, x + 54, y + 20, 2) + ''.join(C(x + u, y + 20, 3.4) + L(x + u, y + 20, x + u, y + (8 if i % 2 else 32), 1.2) for i, u in enumerate([8, 21, 34, 47]))
def pic_chat(x, y):
    return (R(x + 2, y + 2, 34, 14, 'pf', ' rx="5"') + PG([(x + 8, y + 16), (x + 14, y + 16), (x + 8, y + 21)], 'pd')
            + R(x + 20, y + 19, 34, 14, 'pd', ' rx="5" style="opacity:.75"') + PG([(x + 46, y + 33), (x + 40, y + 33), (x + 47, y + 36)], 'pd'))
def pic_gear(x, y):
    cx, cy = x + 28, y + 18; pts = []
    for i in range(32):
        a = i * math.pi / 16; rr = 16 if (i // 2) % 2 == 0 else 12; pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
    return PG(pts) + C(cx, cy, 5, 'pf')
def pic_shield(x, y):
    return P(f'M{x+28},{y+2} L{x+44},{y+8} C{x+44},{y+22} {x+38},{y+30} {x+28},{y+35} C{x+18},{y+30} {x+12},{y+22} {x+12},{y+8} Z', 'pf') + PL([(x + 21, y + 18), (x + 27, y + 24), (x + 36, y + 12)], 2.4)
def pic_balance(x, y):
    return (L(x + 28, y + 4, x + 28, y + 34, 2) + L(x + 18, y + 34, x + 38, y + 34, 2) + L(x + 8, y + 9, x + 48, y + 7, 2)
            + P(f'M{x+2},{y+22} L{x+8},{y+9} L{x+14},{y+22} Z', 'pf', 1.5) + P(f'M{x+42},{y+20} L{x+48},{y+7} L{x+54},{y+20} Z', 'pf', 1.5))
def pic_magnifier(x, y): return C(x + 23, y + 15, 11, 'pf', ' style="stroke-width:2.4"') + L(x + 31, y + 23, x + 42, y + 34, 4)
def pic_checklist(x, y):
    out = ''
    for i in range(3):
        yy = y + 4 + i * 11; out += R(x + 4, yy, 8, 8, 'pf') + L(x + 17, yy + 4, x + 52 - i * 8, yy + 4, 2.2, ';opacity:.7')
        out += PL([(x + 5, yy + 4), (x + 8, yy + 7), (x + 13, yy - 1)], 1.8)
    return out
def pic_pipeline(x, y):
    out = ''
    for i in range(3):
        out += R(x + 1 + i * 20, y + 11, 13, 14, 'pf', ' rx="3"')
        if i < 2: out += L(x + 14 + i * 20, y + 18, x + 20 + i * 20, y + 18, 1.6) + PG([(x + 21 + i * 20, y + 18), (x + 17.5 + i * 20, y + 15.5), (x + 17.5 + i * 20, y + 20.5)], 'pd')
    return out
def pic_split(x, y):
    return R(x + 2, y + 12, 32, 12, 'pd') + R(x + 34, y + 12, 10, 12, 'pd', ' style="opacity:.55"') + R(x + 44, y + 12, 10, 12, 'pd', ' style="opacity:.25"')
def pic_ucurve(x, y):    # a U with its minimum marked
    def fy(t): return y + 4 + 28 * (1 - ((t - 22) / 22) ** 2)
    return PL([(x + 4 + t * 48 / 40, fy(t)) for t in range(41)]) + C(x + 4 + 22 * 48 / 40, fy(22), 3)
def pic_twocurves(x, y):  # training error keeps falling (solid); test error falls, then rises (dashed)
    train = [(x + 3 + t * 50 / 40, y + 4 + 28 * (1 - math.exp(-t / 9))) for t in range(41)]
    test = [(x + 3 + t * 50 / 40, y + 6 + 24 * (1 - math.exp(-t / 7)) - 0.022 * max(0, t - 14) ** 2) for t in range(41)]
    return PL(train) + PL(test, 2, DASH)
def pic_thresh(x, y):
    a = [(x + 2 + t * 52 / 60, y + 36 - 28 * gauss(t, 20, 9)) for t in range(61)]
    b = [(x + 2 + t * 52 / 60, y + 36 - 28 * gauss(t, 40, 9)) for t in range(61)]
    return PG([(x + 2, y + 36)] + a + [(x + 54, y + 36)]) + PL(b, 2, DASH) + L(x + 30, y + 2, x + 30, y + 36, 2)
def pic_roc(x, y):
    return (R(x + 10, y + 2, 34, 34, 'pf', ' style="fill:none"') + L(x + 10, y + 36, x + 44, y + 2, 1.2, DASH + ';opacity:.6')
            + PL([(x + 10 + 34 * t, y + 36 - 34 * t ** 0.3) for t in [i / 20 for i in range(21)]]))
def pic_outlier(x, y):
    r = random.Random(11)
    return ''.join(C(x + 16 + r.uniform(-11, 11), y + 22 + r.uniform(-9, 9), 2.2) for _ in range(12)) + C(x + 47, y + 8, 3, 'pd') + C(x + 47, y + 8, 7, 'pf', ' style="fill:none;stroke-width:1.6"')
def pic_contour(x, y):
    out = ''.join(f'<ellipse class="pf" cx="{x+28}" cy="{y+18}" rx="{rx}" ry="{rx*0.6}" style="fill-opacity:.25"/>' for rx in (26, 18, 10))
    return out + C(x + 28, y + 18, 2.4)
def pic_image(x, y):
    out = ''.join(R(x + 4 + i * 8, y + 2 + j * 8, 7, 7, 'pd', f' style="opacity:{0.2 + 0.6 * ((i * 3 + j * 5) % 7) / 7:.2f}"') for i in range(4) for j in range(4))
    return out + R(x + 3, y + 1, 17, 17, 'pf', ' style="fill:none;stroke-width:2.2"') + L(x + 38, y + 18, x + 46, y + 18, 1.6) + R(x + 47, y + 13, 8, 8, 'pd')
def pic_seq(x, y):
    out = ''.join(R(x + 2 + i * 14, y + 18, 10, 12, 'pf', ' rx="2"') for i in range(4))
    out += ''.join(L(x + 12 + i * 14, y + 24, x + 16 + i * 14, y + 24, 1.4) for i in range(3))
    return out + P(f'M{x+7},{y+16} C{x+7},{y+2} {x+21},{y+2} {x+21},{y+14}', 'ps', 1.6).replace('/>', ' fill="none"/>') + PG([(x + 21, y + 17), (x + 18, y + 12), (x + 24, y + 12)], 'pd')
def pic_graph(x, y):
    nodes = [(8, 10), (26, 4), (46, 12), (14, 30), (38, 30)]; edges = [(0, 1), (1, 2), (0, 3), (3, 4), (2, 4), (1, 4)]
    return ''.join(L(x + nodes[a][0], y + nodes[a][1], x + nodes[b][0], y + nodes[b][1], 1.5) for a, b in edges) + ''.join(C(x + u, y + v, 4) for u, v in nodes)
def pic_dice(x, y):
    return R(x + 14, y + 2, 32, 32, 'pf', ' rx="6"') + ''.join(C(x + u, y + v, 2.6) for u, v in [(22, 10), (30, 18), (38, 26), (22, 26), (38, 10)])
def pic_layers(x, y):
    return ''.join(PG([(x + 10, y + 26 - i * 9), (x + 30, y + 18 - i * 9), (x + 50, y + 26 - i * 9), (x + 30, y + 34 - i * 9)], 'pf') for i in range(3))
def pic_decay(x, y):
    return L(x + 2, y + 35, x + 54, y + 35, 1, ';opacity:.5') + PL([(x + 2 + t * 52 / 40, y + 4 + 30 * (1 - math.exp(-t / 9))) for t in range(41)])
def pic_cosine(x, y):
    return L(x + 2, y + 35, x + 54, y + 35, 1, ';opacity:.5') + PL([(x + 2 + t * 52 / 40, y + 34 - 30 * (0.5 + 0.5 * math.cos(math.pi * t / 40))) for t in range(41)])
def pic_zigzag(x, y):    # an optimizer path that oscillates less and less on its way to the minimum
    pts = [(3, 4), (9, 32), (16, 8), (22, 28), (28, 12), (34, 24), (39, 15), (44, 20), (48, 18)]
    return f'<ellipse class="pf" cx="{x+47}" cy="{y+18}" rx="9" ry="6" style="fill-opacity:.3"/>' + PL([(x + u, y + v) for u, v in pts]) + C(x + 48, y + 18, 2.6)
def pic_podium(x, y):
    return R(x + 4, y + 18, 15, 18, 'pd', ' style="opacity:.55"') + R(x + 20, y + 6, 16, 30, 'pd') + R(x + 37, y + 24, 15, 12, 'pd', ' style="opacity:.3"')
def pic_code(x, y):
    return PL([(x + 16, y + 6), (x + 5, y + 18), (x + 16, y + 30)], 2.6) + PL([(x + 40, y + 6), (x + 51, y + 18), (x + 40, y + 30)], 2.6) + L(x + 32, y + 4, x + 24, y + 32, 2.4)
def pic_spark(x, y):
    def star(cx, cy, r): return PG([(cx, cy - r), (cx + r * .25, cy - r * .25), (cx + r, cy), (cx + r * .25, cy + r * .25), (cx, cy + r), (cx - r * .25, cy + r * .25), (cx - r, cy), (cx - r * .25, cy - r * .25)], 'pd')
    return star(x + 22, y + 20, 15) + star(x + 45, y + 9, 7) + star(x + 46, y + 29, 5)
def pic_globe(x, y):
    return (C(x + 28, y + 18, 16, 'pf', ' style="stroke-width:2"') + f'<ellipse class="ps" cx="{x+28}" cy="{y+18}" rx="7" ry="16" style="fill:none;stroke-width:1.4"/>'
            + L(x + 12, y + 18, x + 44, y + 18, 1.4) + L(x + 15, y + 10, x + 41, y + 10, 1, ';opacity:.6') + L(x + 15, y + 26, x + 41, y + 26, 1, ';opacity:.6'))
def _hf_logo_inner():    # the official logo file, inlined so the map needs no extra request
    import pathlib
    src = (pathlib.Path(__file__).resolve().parents[2] / 'site/img/logos/huggingface.svg').read_text()
    return re.sub(r'\s+', ' ', src[src.index('>') + 1:src.rindex('</svg>')]).strip()
def pic_hflogo(x, y):
    return f'<svg x="{x+8}" y="{y-2}" width="42" height="39" viewBox="0 0 95 88">{_hf_logo_inner()}</svg>'
def pic_book(x, y):
    return P(f'M{x+28},{y+8} C{x+20},{y+3} {x+10},{y+3} {x+4},{y+6} L{x+4},{y+33} C{x+10},{y+30} {x+20},{y+30} {x+28},{y+34} Z', 'pf', 1.6) + P(f'M{x+28},{y+8} C{x+36},{y+3} {x+46},{y+3} {x+52},{y+6} L{x+52},{y+33} C{x+46},{y+30} {x+36},{y+30} {x+28},{y+34} Z', 'pf', 1.6)
def pic_eye(x, y): return P(f'M{x+3},{y+18} Q{x+28},{y-4} {x+53},{y+18} Q{x+28},{y+40} {x+3},{y+18} Z', 'pf', 1.8) + C(x + 28, y + 18, 7, 'pd')
def pic_loop(x, y):
    return P(f'M{x+40},{y+8} A14,14 0 1,0 {x+43},{y+24}', 'ps', 2.6).replace('/>', ' fill="none"/>') + PG([(x + 46, y + 4), (x + 45, y + 15), (x + 35, y + 9)], 'pd')
def pic_text(x, y): return ''.join(L(x + 4, y + 6 + i * 8, x + (52 if i < 3 else 34), y + 6 + i * 8, 3, ';opacity:.75') for i in range(4))
def pic_funnel(x, y): return PG([(x + 6, y + 3), (x + 50, y + 3), (x + 33, y + 20), (x + 33, y + 34), (x + 23, y + 30), (x + 23, y + 20)])
def pic_fan(x, y):
    out = C(x + 6, y + 18, 4)
    for yy in (4, 13, 23, 32): out += L(x + 10, y + 18, x + 44, y + yy, 1.6) + R(x + 45, y + yy - 3.5, 8, 7, 'pd', ' rx="2"')
    return out
def pic_warning(x, y): return PG([(x + 28, y + 2), (x + 50, y + 34), (x + 6, y + 34)]) + L(x + 28, y + 12, x + 28, y + 24, 3) + C(x + 28, y + 29, 1.9)
def pic_people(x, y):
    def person(cx, op): return C(cx, y + 9, 6, 'pd', f' style="opacity:{op}"') + f'<path class="pd" d="M{cx-11},{y+35} Q{cx},{y+12} {cx+11},{y+35} Z" style="opacity:{op}"/>'
    return person(x + 18, '1') + person(x + 38, '.55')
def pic_wave(x, y): return PL([(x + 2 + t * 52 / 60, y + 18 - 13 * math.sin(t / 60 * 4 * math.pi) * math.exp(-t / 90)) for t in range(61)])
def pic_margin(x, y):
    out = L(x + 8, y + 36, x + 48, y + 0, 2.4) + L(x + 1, y + 28, x + 33, y - 0.8, 1.2, DASH) + L(x + 23, y + 36, x + 55, y + 8, 1.2, DASH)
    out += ''.join(C(x + u, y + v, 2.6, 'pd') for u, v in [(6, 8), (12, 4), (4, 16)])
    return out + ''.join(C(x + u, y + v, 2.6, 'pf', ' style="stroke-width:1.6"') for u, v in [(48, 30), (52, 22), (42, 34)])
def pic_rings(x, y):
    r = random.Random(13); out = C(x + 28, y + 18, 15, 'pf', ' style="fill:none;stroke-width:1.2' + DASH + '"')
    for i in range(7):
        a = i * 2 * math.pi / 7; out += C(x + 28 + 15 * math.cos(a), y + 18 + 15 * math.sin(a), 2.2, 'pd', ' style="opacity:.5"')
    return out + ''.join(C(x + 28 + r.uniform(-6, 6), y + 18 + r.uniform(-5, 5), 2.2, 'pd') for _ in range(5))
def pic_basket(x, y):
    return P(f'M{x+6},{y+14} L{x+50},{y+14} L{x+44},{y+34} L{x+12},{y+34} Z', 'pf', 1.8) + P(f'M{x+16},{y+14} Q{x+28},{y-2} {x+40},{y+14}', 'ps', 2).replace('/>', ' fill="none"/>') + C(x + 20, y + 24, 3) + C(x + 30, y + 24, 3) + C(x + 39, y + 24, 3)
def pic_clock(x, y): return C(x + 28, y + 18, 15, 'pf', ' style="stroke-width:2"') + L(x + 28, y + 18, x + 28, y + 8, 2.2) + L(x + 28, y + 18, x + 36, y + 22, 2.2)
def pic_lock(x, y):
    return P(f'M{x+19},{y+16} L{x+19},{y+10} A9,9 0 0,1 {x+37},{y+10} L{x+37},{y+16}', 'ps', 2.6).replace('/>', ' fill="none"/>') + R(x + 14, y + 16, 28, 19, 'pd', ' rx="3"')
def pic_chip(x, y):
    out = R(x + 16, y + 6, 24, 24, 'pf', ' rx="3" style="stroke-width:2"') + R(x + 22, y + 12, 12, 12, 'pd')
    for i in range(3):
        o = 10 + i * 8; out += L(x + 16 + o - 6, y + 1, x + 16 + o - 6, y + 6, 1.4) + L(x + 16 + o - 6, y + 30, x + 16 + o - 6, y + 35, 1.4)
        out += L(x + 11, y + o, x + 16, y + o, 1.4) + L(x + 40, y + o, x + 45, y + o, 1.4)
    return out
def pic_relu(x, y): return L(x + 2, y + 26, x + 54, y + 26, 1, ';opacity:.5') + PL([(x + 2, y + 26), (x + 28, y + 26), (x + 50, y + 3)], 2.4)
def pic_curves3(x, y):
    a = PL([(x + 2 + t * 52 / 40, y + 34 - 30 / (1 + math.exp(-(t - 20) / 3.5))) for t in range(41)], 2)
    b = PL([(x + 2, y + 34), (x + 28, y + 34), (x + 28, y + 4), (x + 54, y + 4)], 1.6, DASH)
    return a + b
def pic_folds(x, y): return ''.join(R(x + 2 + i * 10.6, y + 12, 9, 12, 'pd', f' style="opacity:{1 if i == 2 else .3}"') for i in range(5))
def pic_dropout(x, y):
    base = pic_net(x, y)
    return base + ''.join(L(x + u - 4.5, y + v - 4.5, x + u + 4.5, y + v + 4.5, 2, ';stroke:var(--ink-2)') + L(x + u - 4.5, y + v + 4.5, x + u + 4.5, y + v - 4.5, 2, ';stroke:var(--ink-2)') for u, v in [(28, 14), (28, 32)])
def pic_double(x, y):
    pts = [(0, 8), (.1, 19), (.22, 25), (.32, 20), (.4, 6), (.48, 16), (.6, 24), (.8, 28), (1, 30)]
    return L(x + 2 + 0.4 * 52, y + 2, x + 2 + 0.4 * 52, y + 36, 1, DASH + ';opacity:.6') + PL([(x + 2 + u * 52, y + v) for u, v in pts])
def pic_hand(x, y):
    return R(x + 6, y + 4, 44, 28, 'pf', ' rx="3"') + L(x + 12, y + 12, x + 44, y + 12, 1.6, ';opacity:.6') + L(x + 12, y + 18, x + 36, y + 18, 1.6, ';opacity:.6') + L(x + 12, y + 24, x + 40, y + 24, 1.6, ';opacity:.6') + PL([(x + 34, y + 30), (x + 48, y + 16)], 3)
def pic_arrows(x, y):
    return (L(x + 4, y + 12, x + 44, y + 12, 2.2) + PG([(x + 52, y + 12), (x + 44, y + 7), (x + 44, y + 17)], 'pd')
            + L(x + 52, y + 26, x + 12, y + 26, 2.2, DASH) + PG([(x + 4, y + 26), (x + 12, y + 21), (x + 12, y + 31)], 'pd'))
def pic_residual(x, y):
    return (R(x + 18, y + 18, 20, 14, 'pf', ' rx="3"') + L(x + 2, y + 25, x + 18, y + 25, 1.8) + L(x + 38, y + 25, x + 54, y + 25, 1.8)
            + P(f'M{x+8},{y+25} C{x+8},{y+4} {x+48},{y+4} {x+48},{y+22}', 'ps', 1.8).replace('/>', ' fill="none"/>') + C(x + 48, y + 25, 3))
def pic_bandit(x, y):
    return ''.join(R(x + 3 + i * 18, y + 6, 14, 24, 'pf', ' rx="3"') + C(x + 10 + i * 18, y + 18, 3.4, 'pd', f' style="opacity:{[.4, 1, .65][i]}"') for i in range(3))
def pic_puzzle(x, y):
    return R(x + 6, y + 8, 20, 20, 'pd', ' style="opacity:.55"') + R(x + 30, y + 8, 20, 20, 'pf') + C(x + 28, y + 18, 4, 'pd')
def pic_qmark(x, y):
    return C(x + 28, y + 18, 16, 'pf', ' style="stroke-width:2"') + P(f'M{x+22},{y+13} Q{x+22},{y+6} {x+28},{y+6} Q{x+34},{y+6} {x+34},{y+12} Q{x+34},{y+17} {x+28},{y+19} L{x+28},{y+23}', 'ps', 2.4).replace('/>', ' fill="none"/>') + C(x + 28, y + 28, 1.8)

PICS = {k[4:]: v for k, v in globals().items() if k.startswith('pic_')}

# Course icon library (site/js/icons-data.js, instructor Dec 2026): map cards use a library icon, drawn as an outline in
# the card's color, wherever one fits every branch that uses that picture; the other pictures keep their drawing above.
ICON_FOR = {'checklist': 'bench', 'layers': 'dl', 'grid': 'feat', 'scatter': 'reg', 'ucurve': 'loss', 'code': 'py', 'balance': 'fair',
            'bell': 'prob', 'clusters': 'unsup', 'split': 'split', 'tree': 'tree', 'vectors': 'emb', 'decay': 'train', 'descent': 'gd',
            'neuron': 'neuron', 'net': 'nn', 'lock': 'priv', 'chat': 'chat', 'sigmoid': 'logit', 'seq': 'llm', 'chip': 'gpu',
            'podium': 'board', 'pipeline': 'pipe', 'margin': 'svm', 'folds': 'cv', 'outlier': 'anom', 'contour': 'gd', 'bandit': 'rl', 'relu': 'act',
            'bars': 'bars', 'arrows': 'map', 'people': 'people', 'warning': 'warn', 'loop': 'iter', 'graph': 'graph', 'qmark': 'quest',
            'gear': 'eng', 'twocurves': 'lcurve', 'rings': 'norm', 'clock': 'time', 'dice': 'dice', 'globe': 'world', 'image': 'img',
            'zigzag': 'path', 'timeline': 'hist', 'text': 'token', 'spark': 'gen', 'book': 'book', 'funnel': 'funnel', 'fan': 'fan',
            'rv': 'dice', 'sum': 'sigma', 'two': 'reg', 'avg': 'sigma', 'magnifier': 'cm', 'hand': 'feat', 'thresh': 'thresh', 'roc': 'roc',
            'basket': 'basket', 'wave': 'wave', 'curves3': 'act', 'residual': 'resid', 'cosine': 'sched', 'double': 'ddesc'}   # hflogo keeps the official logo
def _library():
    import subprocess, pathlib
    js = pathlib.Path(__file__).resolve().parents[2] / 'site/js/icons-data.js'
    out = subprocess.run(['node', '-e', f"global.window={{}};require({json.dumps(str(js))});process.stdout.write(JSON.stringify(window.COURSE_ICONS.groups))"],
                         capture_output=True, text=True, check=True).stdout
    return {it[0]: it[2] for _, _, items in json.loads(out) for it in items}
LIB = _library()
assert all(v in LIB for v in ICON_FOR.values()), [v for v in ICON_FOR.values() if v not in LIB]
def card_pic(pic, x, y, w):
    """The picture in a map card's top right corner: a library icon if one is mapped, else the drawing."""
    key = pic[5:] if pic.startswith('icon:') else ICON_FOR.get(pic)   # 'icon:<key>' in a spec names a library icon directly
    if key:
        return f'<svg class="licon" x="{f(x + w - 60)}" y="{f(y + 6)}" width="38" height="38" viewBox="0 0 24 24" aria-hidden="true">{LIB[key]}</svg>'
    return f'<g class="pic" transform="translate({f(x + w - 72)},{f(y + 5)}) scale(1.1)">{PICS[pic](0, 0)}</g>'

# ---------------------------------------------------------------- layout
VW, VH = 640, 400
def box_h(k): return 80 + (k - 1) * 23
def fit_h(k, slot, i):
    """Height of a box with k entries in a slot of the given height: box_h(k), or the slot itself when that is
    too tall. A shortened box packs its rows closer (see rows()), down to 18 px apart."""
    h = box_h(k)
    if h <= slot + 0.5: return h
    assert k > 1 and 56 + 16 + (k - 1) * 18 <= slot + 0.5, f'part {i} has too many entries ({k}) for its slot'
    return slot
def rows(k, h):
    """(first row offset, row step) for k entries in a box of height h: 62 and 23 normally, tighter when shortened."""
    if h >= box_h(k) - 0.5: return 62, 23
    return 56, (h - 56 - 16) / (k - 1)
TITLE_MAX = {'top': 17, 'side': 13}   # characters; the title shares its row with the 62 px picture
ITEM_MAX = 21                          # characters of visible text (math counts by its source length / 2)
BRANCH_MAX = 15

def vis_len(s):
    s2 = re.sub(r'\\\((.*?)\\\)', lambda m: 'x' * max(1, len(re.sub(r'\\[a-zA-Z]+|[{}^_ ]', '', m.group(1)))), s)
    return len(html.unescape(s2))

def layout(parts):
    n = len(parts); ks = [len(p['items']) for p in parts]
    if n == 5:
        ht = box_h(ks[0]); boxes = [(196, 2, 248, ht, 'top')]
        a = ht + 12; mid = (a + VH - 2) / 2
        regions = [(a, mid - 3), (mid + 3, VH - 2)]
        for (r0, r1), pair in zip(regions, [(1, 2), (3, 4)]):
            for side, i in zip(('L', 'R'), pair):
                h = fit_h(ks[i], r1 - r0, i)
                boxes.append((6 if side == 'L' else 434, (r0 + r1) / 2 - h / 2, 200, h, side))
        boxes = [boxes[0], boxes[1], boxes[2], boxes[3], boxes[4]]
        center = (320, (regions[0][0] + regions[0][1]) / 2 * 0.5 + (regions[1][0] + regions[1][1]) / 2 * 0.5 - 10)
    elif n == 4:
        boxes = []
        for (r0, r1), pair in zip([(2, 196), (204, 398)], [(0, 1), (2, 3)]):
            for side, i in zip(('L', 'R'), pair):
                h = fit_h(ks[i], r1 - r0, i)
                boxes.append((6 if side == 'L' else 424, (r0 + r1) / 2 - h / 2, 210, h, side))
        center = (320, 200)
    else:
        raise ValueError(f'a map needs 4 or 5 parts, got {n}')
    return boxes, center

def branch_end(b):
    x, y, w, h, side = b
    if side == 'top': return (x + w / 2, y + h)
    return ((x + w) if side == 'L' else x, y + h / 2)

def chip_spot(cx, cy, rx, ry, end, boxes, label):
    """Where the label chip of a branch goes: on the branch (the line passes through the chip), clear of the center
    and of every box. Prefers no sideways shift, then the middle of the free stretch."""
    cw, ch = len(label) * 6.7 + 18, 20
    def clear(px, py):
        r = (px - cw / 2, py - ch / 2, px + cw / 2, py + ch / 2)
        pts = [(r[0], r[1]), (r[2], r[1]), (r[0], r[3]), (r[2], r[3]), (px, r[1]), (px, r[3]), (r[0], py), (r[2], py)]
        if any(((u - cx) / rx) ** 2 + ((v - cy) / ry) ** 2 < 1.03 for u, v in pts): return False
        if r[0] < 2 or r[2] > VW - 2 or r[1] < 2 or r[3] > VH - 2: return False
        return not any(r[0] < x + w + 4 and r[2] > x - 4 and r[1] < y + h + 4 and r[3] > y - 4 for x, y, w, h, _ in boxes)
    cand = []
    for i in range(201):
        t = i / 200; px, py = cx + (end[0] - cx) * t, cy + (end[1] - cy) * t
        for off in range(0, int(cw / 2) - 8, 2):
            for sgn in ((1,) if off == 0 else (1, -1)):
                if clear(px + sgn * off, py): cand.append((off, t, px + sgn * off, py))
    assert cand, f'no room for the branch label {label!r}'
    best_off = min(c[0] for c in cand); row = [c for c in cand if c[0] <= best_off + 4]
    tmid = (min(c[1] for c in row) + max(c[1] for c in row)) / 2
    _, _, x, y = min(row, key=lambda c: (c[0], abs(c[1] - tmid)))
    return x, y

def wrap(s, n=13):
    words, lines, cur = s.split(), [], ''
    for w_ in words:
        if cur and len(cur) + 1 + len(w_) > n: lines.append(cur); cur = w_
        else: cur = (cur + ' ' + w_).strip()
    return lines + [cur]

def item(x, y, uid, label, w, fs=13.5):
    return (f'<foreignObject x="{f(x)}" y="{f(y - fs * 1.05)}" width="{f(w)}" height="{f(fs * 2.1)}">'
            f'<div xmlns="http://www.w3.org/1999/xhtml" class="fo ink" style="font-size:{fs}px;text-align:left;font-weight:500">'
            f'<span data-unit="{uid}"><span class="secno"></span>{label}</span></div></foreignObject>')

def strip_tex(s): return re.sub(r'\\\(|\\\)|\\mathbb\{(.)\}|\\', lambda m: m.group(1) or '', s)

def build_svg(no, short, title, parts):
    boxes, (cx, cy) = layout(parts)
    lines = [no] + wrap(short)
    rx = max(70, max(len(l) for l in lines) * 5.3 + 14); ry = 18 + 8.5 * len(lines)
    aria = f'Mind map of Section {no}, {title}. ' + ' '.join(
        f"{p['branch'].capitalize()}: {lower_first(p['title'])}, with " + ', '.join(strip_tex(l) for _, l in p['items']) + '.' for p in parts)
    g = [f'<svg class="fig big xl secmap" viewBox="0 0 {VW} {VH}" role="img" aria-label="{html.escape(aria, quote=True)}">']
    for b, p in zip(boxes, parts):
        x, y, w, h, side = b; ex, ey = branch_end(b); col = p['col']
        lx, ly = chip_spot(cx, cy, rx, ry, (ex, ey), boxes, p['branch'])
        g.append('<g class="f">')
        g.append(f'<g class="{col}"><line class="ps" x1="{f(cx)}" y1="{f(cy)}" x2="{f(ex)}" y2="{f(ey)}" style="stroke-width:2.6;opacity:.8"/></g>')
        g.append(f'<g class="{col}"><foreignObject x="{f(lx - 70)}" y="{f(ly - 11)}" width="140" height="22"><div xmlns="http://www.w3.org/1999/xhtml" class="fo pt" style="font-size:12.5px;text-align:center;line-height:22px"><span class="chip" style="background:var(--surface);padding:1px 7px;border-radius:10px;border:1px solid currentColor">{p["branch"]}</span></div></foreignObject></g>')
        g.append(f'<g class="{col}"><rect class="pf" x="{f(x)}" y="{f(y)}" width="{f(w)}" height="{f(h)}" rx="12" style="stroke-width:2"/>{M(x + 12, y + 24, p["title"], "pt h", fs=16)}'
                 f'{card_pic(p["pic"], x, y, w)}</g>')
        y0, dy = rows(len(p['items']), h)
        for i, (uid, lab) in enumerate(p['items']):
            g.append(f'<g class="{col}">{item(x + 12, y + y0 + i * dy, uid, lab, w - 18)}</g>')
        g.append('</g>')
    tl = ''.join(M(cx, cy - (len(lines) - 1) * 8.5 + 2 + i * 17, l, 'pt h', 'middle', fs=16 if i == 0 else 15) for i, l in enumerate(lines))
    g.append(f'<g class="p-maroon"><ellipse class="pf" cx="{f(cx)}" cy="{f(cy)}" rx="{f(rx)}" ry="{f(ry)}" style="stroke-width:2.4"/>{tl}</g>')
    g.append('</svg>')
    return ''.join(g)

# ---------------------------------------------------------------- course plan, files, splice
def plan_shorts():
    js = open(os.path.join(ROOT, 'js', 'course-plan.js')).read()
    return {m.group(1): (m.group(2), m.group(3)) for m in re.finditer(r"slug:\s*'([^']+)',\s*title:\s*'((?:[^'\\]|\\.)*)',\s*short:\s*'([^']+)'", js)}

def lower_first(t):
    """Lower-case the first word for use inside a sentence, unless it is a name or an acronym (ReLU, SVD, Apriori)."""
    w0 = t.split()[0]
    plain = w0[0].isupper() and (len(w0) == 1 or w0[1:].islower())
    return t[0].lower() + t[1:] if plain and w0 not in KEEP_CASE else t
KEEP_CASE = {'Bayes', "Bayes'", 'Hugging', 'Adam', 'Apriori', 'Elo', 'Xavier', 'He', 'ImageNet', 'Python', 'Gaussian', 'Huber', 'Nesterov'}

def process(relpath, spec, shorts):
    fn = os.path.join(ROOT, 'lectures', relpath + '.html'); s = open(fn).read()
    ch, sec = int(relpath[2:4]), int(relpath.split('/')[1][:2]); no = f'{ch}.{sec}'
    slug = relpath.split('/')[1][3:]; title, short = shorts[slug]; title = title.replace("\\'", "'")
    units = re.findall(r'<section class="unit([^"]*)" data-id="([^"]+)"', s)
    head = next(i for c, i in units if 'section-head' in c)
    teach = [i for c, i in units if 'section-head' not in c and 'py' not in c.split() and not i.endswith('-glance')]
    gid = head[:-5] + '-glance' if head.endswith('-head') else head.split('-')[0] + '-glance'
    assert sum(1 for _, i in units if i == gid) <= 1
    parts = []
    for col, ptitle, pic, branch, items in spec['parts']:
        assert pic in PICS or pic[5:] in LIB, f'{relpath}: unknown picture {pic}'
        side_max = TITLE_MAX['top'] if (len(spec['parts']) == 5 and not parts) else TITLE_MAX['side']
        assert len(ptitle) <= side_max, f'{relpath}: title too long: {ptitle!r} ({len(ptitle)} > {side_max})'
        assert len(branch) <= BRANCH_MAX, f'{relpath}: branch label too long: {branch!r}'
        res = []
        for suf, lab in items:
            cand = [i for i in teach if i == suf or re.sub(r'^(c\d+-s\d+|l\d+)-', '', i) == suf]
            assert len(cand) == 1, f'{relpath}: entry {suf!r} matches {cand}'
            assert vis_len(lab) <= ITEM_MAX, f'{relpath}: entry too long: {lab!r} ({vis_len(lab)} > {ITEM_MAX})'
            res.append((cand[0], lab))
        parts.append({'col': col, 'title': ptitle, 'pic': pic, 'branch': branch, 'items': res})
    svg = build_svg(no, spec.get('center', short), title, parts)
    names = [lower_first(p['title']) for p in parts]
    cap = spec.get('caption') or (f'The section as a mind map: {", ".join(names[:-1])} and {names[-1]}. '
                                  'Each entry shows its subsection number; click one to go there.')
    notes = f'\n  <p class="notes-only">{spec["notes"]}</p>' if spec.get('notes') else ''
    speaker = spec.get('speaker') or ('The center shows first; each click adds one branch: ' + ', '.join(p['branch'] for p in parts) + '. One sentence per branch, then move on.')
    unit = (f'<section class="unit" data-id="{gid}" data-title="The section at a glance">\n'
            f'  <h3 class="sub">The section at a glance</h3>\n  <figure>\n    {svg}\n'
            f'    <figcaption><b>Figure.</b> {cap}</figcaption>\n  </figure>{notes}\n  <div class="speaker">{speaker}</div>\n</section>')
    old = re.search(r'<section class="unit" data-id="(' + re.escape(gid) + r'|c02-s04-map)".*?</section>', s, re.S)
    if old: s = s[:old.start()] + unit + s[old.end():]
    else:
        h = re.search(r'<section class="unit section-head"[^>]*>.*?</section>\n?', s, re.S)
        s = s[:h.end()] + '\n' + unit + '\n' + ('' if s[h.end():].startswith('\n') else '\n') + s[h.end():]
    open(fn, 'w').write(s)
    used = {u for p in parts for u, _ in p['items']}
    return no, len(used), len(teach)

if __name__ == '__main__':
    only = sys.argv[1] if len(sys.argv) > 1 else ''
    shorts = plan_shorts()
    bad = 0
    for rel, spec in SPECS.items():
        if only in rel:
            try:
                no, used, total = process(rel, spec, shorts)
                print(f'{no:6} {rel:34} entries {used}/{total} teaching units')
            except AssertionError as e:
                bad += 1; print(f'FAILED {rel}: {e}')
    sys.exit(1 if bad else 0)
