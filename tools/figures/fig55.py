"""Section 5.5 (association rules, Apriori): computed figures.
    cd tools/figures && python3 fig55.py && python3 layout55.py && python3 secmaps.py ch05
Writes fig55.json (one SVG string per figure, plus _num with every number the section quotes).
Two data sets: the shop's ten baskets (the running example, also used by the simulation c5apriori, the Python cell
and the exercise) and the five transactions of the instructor's deck (Milk, Bread, Diapers, Beer, Butter)."""
import json, math, os
from itertools import combinations
from svgkit import f, arrow, text
from fig51 import svg, licon

HERE = os.path.dirname(os.path.abspath(__file__))
OUT, NUM = {}, {}
def bold(x, y, s, cls='sm pt', anchor=None): return text(x, y, s, cls, anchor, ' style="font-weight:700"')

# ------------------------------------------------------------------ data and the algorithm
SHOP_ITEMS = ['Bread', 'Milk', 'Eggs', 'Chips', 'Salsa']
SHOP = [{'Bread', 'Milk'}, {'Bread', 'Eggs', 'Chips', 'Salsa'}, {'Milk', 'Chips', 'Salsa'}, {'Bread', 'Milk', 'Chips', 'Salsa'},
        {'Bread', 'Milk', 'Chips'}, {'Bread', 'Milk', 'Eggs'}, {'Bread', 'Milk'}, {'Chips', 'Salsa'}, {'Bread', 'Milk', 'Eggs'}, {'Bread', 'Eggs'}]
DECK_ITEMS = ['Milk', 'Bread', 'Diapers', 'Beer', 'Butter']
DECK = [{'Milk', 'Bread'}, {'Milk', 'Diapers', 'Beer'}, {'Milk', 'Bread', 'Diapers'}, {'Bread', 'Butter'}, {'Milk', 'Bread', 'Diapers'}]
INI = {'Bread': 'B', 'Milk': 'M', 'Eggs': 'E', 'Chips': 'C', 'Salsa': 'S'}
COL = {'Bread': 'p-gold', 'Milk': 'p-blue', 'Eggs': 'p-orange', 'Chips': 'p-rose', 'Salsa': 'p-green'}   # one color per item, everywhere

def cnt(D, s): return sum(set(s) <= b for b in D)
def supp(D, s): return cnt(D, s) / len(D)
def metrics(D, A, B):
    s = supp(D, set(A) | set(B)); c = s / supp(D, A); return s, c, c / supp(D, B)
def canon(items, s): return tuple(i for i in items if i in s)
def apriori(D, items, smin):
    """level-wise search; returns frequent {itemset: count}, the candidates counted per level, and pruned candidates per level"""
    need = smin * len(D) - 1e-9; freq, levels = {}, []
    level = [(i,) for i in items]
    while level:
        counts = {c: cnt(D, c) for c in level}; keep = [c for c in level if counts[c] >= need]
        freq.update({c: counts[c] for c in keep}); k = len(level[0]) + 1
        joined = sorted({canon(items, set(a) | set(b)) for a in keep for b in keep if len(set(a) | set(b)) == k}, key=lambda c: [items.index(i) for i in c])
        pruned = [c for c in joined if not all(s in freq for s in combinations(c, k - 1))]
        levels.append(dict(counted=counts, keep=keep))
        if pruned: levels[-1]['pruned_next'] = pruned
        level = [c for c in joined if c not in pruned]
    return freq, levels
def name(s): return '{' + ', '.join(s) + '}'

# ------------------------------------------------------------------ the numbers the section quotes, checked
one = {i: cnt(SHOP, [i]) for i in SHOP_ITEMS}
assert one == {'Bread': 8, 'Milk': 7, 'Eggs': 4, 'Chips': 5, 'Salsa': 4}
F3, L3 = apriori(SHOP, SHOP_ITEMS, 0.3); F2, L2 = apriori(SHOP, SHOP_ITEMS, 0.2)
c3 = sum(len(l['counted']) for l in L3); c2 = sum(len(l['counted']) for l in L2)
assert (c3, len(F3), c2, len(F2)) == (16, 10, 20, 17)
pairs = {p: cnt(SHOP, p) for p in combinations(SHOP_ITEMS, 2)}
assert pairs[('Bread', 'Milk')] == 6 and pairs[('Chips', 'Salsa')] == 4 and pairs[('Eggs', 'Salsa')] == 1
assert [c for c in L3[2]['counted']] == [('Bread', 'Milk', 'Chips')] and L3[2]['counted'][('Bread', 'Milk', 'Chips')] == 2
R = {'MB': metrics(SHOP, ['Milk'], ['Bread']), 'CS': metrics(SHOP, ['Chips'], ['Salsa']), 'CB': metrics(SHOP, ['Chips'], ['Bread'])}
assert [round(v, 2) for v in R['MB']] == [.6, .86, 1.07] and [round(v, 2) for v in R['CS']] == [.4, .8, 2.0] and [round(v, 2) for v in R['CB']] == [.3, .6, .75]
assert 3 ** 5 - 2 ** 6 + 1 == 180
NUM['shop'] = dict(one=one, counted03=c3, freq03=len(F3), counted02=c2, freq02=len(F2), rules=R,
                   level2=[(name(p), n) for p, n in sorted(pairs.items(), key=lambda t: -t[1])])
NUM['poll'] = 0.9 / 0.95

# the deck's five transactions
d1 = {i: cnt(DECK, [i]) for i in DECK_ITEMS}
assert d1 == {'Milk': 4, 'Bread': 4, 'Diapers': 3, 'Beer': 1, 'Butter': 1}
pos = metrics(DECK, ['Diapers'], ['Milk']); neg = metrics(DECK, ['Milk', 'Diapers'], ['Bread'])
assert abs(pos[0] - .6) < 1e-12 and abs(pos[1] - 1) < 1e-12 and abs(pos[2] - 1.25) < 1e-12
assert abs(neg[0] - .4) < 1e-12 and abs(neg[1] - 2 / 3) < 1e-12 and abs(neg[2] - 5 / 6) < 1e-12
FD40, LD40 = apriori(DECK, DECK_ITEMS, .4); FD60, LD60 = apriori(DECK, DECK_ITEMS, .6)
cd40 = sum(len(l['counted']) for l in LD40); cd60 = sum(len(l['counted']) for l in LD60)
assert (cd40, len(FD40)) == (9, 7) and (cd60, len(FD60)) == (8, 5)
assert LD60[1].get('pruned_next') == [('Milk', 'Bread', 'Diapers')]
rev = metrics(DECK, ['Milk'], ['Diapers'])     # the reverse rule: confidence 3/4
ALT = [set(b) for b in DECK]; ALT[1].add('Bread')   # one changed item: Bread also in T2
alt = metrics(ALT, ['Milk', 'Diapers'], ['Bread'])
assert abs(alt[1] - 1) < 1e-12 and abs(alt[2] - 1) < 1e-12
NUM['deck'] = dict(one=d1, pos=pos, neg=neg, rev=rev, alt=alt, c40=cd40, f40=len(FD40), c60=cd60, f60=len(FD60),
                   freq40={name(k): v for k, v in FD40.items()}, freq60={name(k): v for k, v in FD60.items()})

# ================================================================== 1. where rules are used
def uses():
    W, H = 640, 250; g = ''
    cards = [('p-blue', 'basket', 'Retail', 'which products sell together', '{Chips} → {Salsa}'),
             ('p-teal', 'people', 'Recommendations', 'bought this, also bought that', '{Book 1} → {Book 2}'),
             ('p-purple', 'world', 'Web usage', 'pages opened in one visit', '{Pricing} → {Sign-up}'),
             ('p-rose', 'sec', 'Medicine', 'findings on one patient record', '{Fever, Cough} → {Test X}'),
             ('p-gold', 'warn', 'Fault logs', 'alarms raised in one incident', '{Alarm 3} → {Pump stop}'),
             ('p-green', 'data', 'Any yes/no table', 'one row per event, yes/no columns', 'columns that are 1 together')]
    for j, (cls, icn, t, s, ex) in enumerate(cards):
        x = 6 + (j % 3) * 211; y = 8 + (j // 3) * 120
        g += f'<g class="f {cls}"><rect class="pf" x="{x}" y="{y}" width="205" height="112" rx="12"/>' + licon(icn, x + 12, y + 12, 30)
        g += bold(x + 52, y + 33, t, 'pt h') + text(x + 14, y + 64, s, 'sm')
        g += f'<rect x="{x + 12}" y="{y + 76}" width="181" height="26" rx="13" style="fill:var(--surface);stroke:var(--pc);stroke-width:1"/>' + text(x + 102.5, y + 94, ex, 'sm pt', 'middle') + '</g>'
    OUT['uses'] = svg((W, H), 'Six places where association rules are mined, each with an example rule. Retail: which products sell together, Chips then Salsa. Recommendations: people who bought this also bought, Book 1 then Book 2. Web usage: pages opened in one visit, Pricing then Sign-up. Medicine: findings on one patient record. Fault logs: alarms raised in one incident. Any yes/no table with one row per event and one column per item.', g, 'fig big xl')

# ================================================================== 2. baskets -> a table of zeros and ones
def baskets():
    W, H = 640, 300; g = ''
    y0, rh = 40, 25
    g += bold(10, 22, 'The receipts', 'h') + bold(330, 22, 'The same data as a 0/1 table', 'h')
    for r, b in enumerate(SHOP):
        y = y0 + r * rh
        g += text(14, y + 17, f'{r + 1}', 'sm', None, ' style="font-weight:700"')
        x = 38
        for it in SHOP_ITEMS:
            if it in b:
                w = 8.2 * len(it) + 14
                g += f'<g class="{COL[it]}"><rect class="pf" x="{f(x)}" y="{y + 3}" width="{f(w)}" height="19" rx="9.5" style="stroke-width:1.1"/>' + text(x + w / 2, y + 17, it, 'sm', 'middle') + '</g>'
                x += w + 4
    g += f'<g class="p-slate">{arrow(282, 165, 318, 165, "ps", 2.2)}</g>'
    cx0, cw = 360, 52
    for j, it in enumerate(SHOP_ITEMS):
        g += f'<g class="{COL[it]}">' + bold(cx0 + j * cw + cw / 2, y0 - 4, it, 'sm pt', 'middle') + '</g>'
    for r, b in enumerate(SHOP):
        y = y0 + r * rh
        g += text(344, y + 17, f'{r + 1}', 'sm', 'end', ' style="font-weight:700"')
        for j, it in enumerate(SHOP_ITEMS):
            x = cx0 + j * cw
            if it in b: g += f'<g class="{COL[it]}"><rect class="pd" x="{x + 3}" y="{y + 2}" width="{cw - 6}" height="{rh - 4}" rx="4"/></g>' + f'<text class="sm" x="{x + cw / 2}" y="{y + 17}" text-anchor="middle" style="fill:var(--surface);font-weight:700">1</text>'
            else: g += f'<rect x="{x + 3}" y="{y + 2}" width="{cw - 6}" height="{rh - 4}" rx="4" style="fill:var(--sunk);stroke:var(--line)"/>' + text(x + cw / 2, y + 17, '0', 'sm', 'middle', ' style="fill:var(--ink-2)"')
    OUT['baskets'] = svg((W, H), 'Left: the ten receipts of the shop, one row each, with the items as colored tags. Basket 1: Bread, Milk. 2: Bread, Eggs, Chips, Salsa. 3: Milk, Chips, Salsa. 4: Bread, Milk, Chips, Salsa. 5: Bread, Milk, Chips. 6: Bread, Milk, Eggs. 7: Bread, Milk. 8: Chips, Salsa. 9: Bread, Milk, Eggs. 10: Bread, Eggs. Right: the same data as a table of zeros and ones with one row per basket and one column per item.', g)

# ================================================================== 3. support of every item and pair, with the threshold
def support_fig():
    W, H = 640, 236; g = ''
    items = [((i,), one[i]) for i in SHOP_ITEMS]; prs = sorted(pairs.items(), key=lambda t: -t[1])
    y0, hh = 30, 170
    def panel(rows, x0, xw, title):
        o = ''; vals = []; rh = hh / len(rows); X = lambda v: x0 + v * xw
        o += bold(x0 - 8, 16, title, 'sm', 'end')
        for v in (0, .2, .4, .6, .8):
            o += f'<line x1="{f(X(v))}" y1="{y0 - 4}" x2="{f(X(v))}" y2="{y0 + hh + 4}" style="stroke:var(--line);stroke-width:1"/>' + text(X(v), y0 + hh + 20, f'{v:g}', 'sm', 'middle')
        bh = min(rh - 4, 20)
        for r, (st, n) in enumerate(rows):
            y = y0 + r * rh + (rh - bh) / 2; v = n / 10; ok = v >= .3 - 1e-9
            lab = st[0] if len(st) == 1 else ' + '.join(st)
            o += text(x0 - 8, y + bh / 2 + 4.5, lab, 'sm', 'end', '' if ok else ' style="fill:var(--ink-2)"')
            if ok: o += f'<g class="p-teal"><rect class="pd" x="{x0}" y="{f(y)}" width="{f(X(v) - x0)}" height="{f(bh)}" rx="3"/></g>'
            else: o += f'<rect x="{x0}" y="{f(y)}" width="{f(X(v) - x0)}" height="{f(bh)}" rx="3" style="fill:var(--sunk);stroke:var(--ink-2);stroke-width:1"/>'
            vals.append(text(X(v) + 4, y + bh / 2 + 4.5, f'{v:.1f}', 'sm', None, ' style="paint-order:stroke;stroke:var(--surface);stroke-width:4px;stroke-linejoin:round"'))
        o += f'<g class="f p-rose"><line class="ps" x1="{f(X(.3))}" y1="{y0 - 12}" x2="{f(X(.3))}" y2="{y0 + hh + 6}" style="stroke-width:2.2;stroke-dasharray:6 4"/>' + bold(X(.3) + 5, y0 - 14, 's<tspan dy="3" style="font-size:.75em">min</tspan><tspan dy="-3"> = 0.3</tspan>', 'sm pt') + '</g>'
        return o + ''.join(vals)
    g += panel(items, 62, 210, 'items') + panel(prs, 420, 200, 'pairs')
    g += text(320, H - 2, 'support = share of the 10 baskets that contain the itemset', 'sm', 'middle')
    OUT['support'] = svg((W, H), 'Bar charts of the support of every single item (left) and every pair (right) in the ten baskets. Items: Bread 0.8, Milk 0.7, Eggs 0.4, Chips 0.5, Salsa 0.4. Pairs: Bread and Milk 0.6; Bread and Eggs 0.4; Chips and Salsa 0.4; Bread and Chips 0.3; Milk and Chips 0.3; Bread and Salsa, Milk and Eggs, Milk and Salsa 0.2; Eggs and Chips, Eggs and Salsa 0.1. A dashed line at the minimum support 0.3 separates the frequent itemsets, in color, from the rest, in gray.', g)

# ================================================================== 4. confidence: the five Chips baskets
def conf_fig():
    W, H = 640, 236; g = ''
    bw, gap, y0 = 56, 7.5, 34
    for r, b in enumerate(SHOP):
        x = 8 + r * (bw + gap); chips = 'Chips' in b; both = chips and 'Salsa' in b
        st = 'stroke:var(--pc);stroke-width:2.6' if chips else 'stroke:var(--line);stroke-width:1.2;stroke-dasharray:4 3'
        g += f'<g class="p-rose"><rect x="{f(x)}" y="{y0}" width="{bw}" height="118" rx="8" style="fill:{"var(--ps)" if chips else "var(--surface)"};{st}"/></g>'
        g += text(x + bw / 2, y0 - 8, f'{r + 1}', 'sm', 'middle', ' style="font-weight:700"')
        for k, it in enumerate([i for i in SHOP_ITEMS if i in b]):
            g += f'<g class="{COL[it]}"><rect class="pd" x="{f(x + 5)}" y="{y0 + 7 + k * 27}" width="{bw - 10}" height="22" rx="5"/></g>' + f'<text class="sm" x="{f(x + bw / 2)}" y="{y0 + 22 + k * 27}" text-anchor="middle" style="fill:var(--surface);font-weight:700">{it}</text>'
        if both: g += f'<g class="f p-green">' + f'<path class="ps" d="M{f(x + bw / 2 - 9)},{y0 + 136} l6,7 l12,-14" style="fill:none;stroke-width:3;stroke-linecap:round;stroke-linejoin:round"/>' + '</g>'
    g += '<g class="f">' + f'<g class="p-rose">' + bold(8, 200, '5 baskets contain Chips (thick outline);', 'sm pt') + '</g>' + f'<g class="p-green">' + bold(246, 200, '4 of them also contain Salsa (tick).', 'sm pt') + '</g>'
    g += text(8, 224, 'confidence({Chips} → {Salsa}) = 4 / 5 = 0.8, while Salsa is in only 4 of all 10 baskets (0.4).', 'sm') + '</g>'
    OUT['conf'] = svg((W, H), 'The ten baskets drawn as columns of colored item tags. The five baskets that contain Chips (2, 3, 4, 5 and 8) have a thick outline; four of them (2, 3, 4 and 8) also contain Salsa and get a tick. Confidence of Chips then Salsa is 4 out of 5, 0.8, while Salsa is in only 4 of all 10 baskets, 0.4.', g)

# ================================================================== 5. lift: actual against expected co-occurrence
def lift_fig():
    W, H = 640, 252; g = ''
    cases = [('Chips', 'Salsa', 'p-green', 'above 1: positive association'),
             ('Milk', 'Bread', 'p-slate', 'near 1: close to independent'),
             ('Chips', 'Bread', 'p-rose', 'below 1: negative association')]
    out = []
    for j, (a, b, cls, cap) in enumerate(cases):
        x0 = 8 + j * 212; act = supp(SHOP, [a, b]); exp = supp(SHOP, [a]) * supp(SHOP, [b]); lf = act / exp
        out.append(dict(rule=f'{a}->{b}', actual=act, expected=exp, lift=lf))
        g += f'<g class="f {cls}"><rect class="pf" x="{x0}" y="6" width="204" height="240" rx="12" style="stroke-width:1.4"/>'
        g += bold(x0 + 102, 30, f'{{{a}}} → {{{b}}}', 'pt h', 'middle')
        base, sc = 186, 210
        for k, (v, lab, sty) in enumerate([(exp, 'expected', 'class="pf" style="stroke-dasharray:5 3;stroke-width:1.6"'), (act, 'actual', 'class="pd"')]):
            bx = x0 + 42 + k * 70
            g += f'<rect {sty} x="{bx}" y="{f(base - v * sc)}" width="50" height="{f(v * sc)}" rx="3"/>' + bold(bx + 25, base - v * sc - 6, f'{v:.2f}', 'sm pt', 'middle') + text(bx + 25, base + 16, lab, 'sm', 'middle')
        g += f'<line x1="{x0 + 30}" y1="{base}" x2="{x0 + 174}" y2="{base}" style="stroke:var(--ink-2);stroke-width:1.2"/>'
        g += bold(x0 + 102, 220, f'lift = {act:.2f} / {exp:.2f} = {lf:.2f}', 'sm pt', 'middle') + text(x0 + 102, 238, cap, 'sm', 'middle') + '</g>'
    NUM['lift'] = out
    OUT['lift'] = svg((W, H), 'Three panels, one per rule, each comparing the expected support of the pair if the two items were independent, supp(A) times supp(B), with the actual support. Chips then Salsa: expected 0.20, actual 0.40, lift 2.00. Milk then Bread: expected 0.56, actual 0.60, lift 1.07. Chips then Bread: expected 0.40, actual 0.30, lift 0.75.', g)

# ================================================================== 6. how fast the number of itemsets grows
def explosion():
    W, H = 640, 250; g = ''
    ds = [5, 10, 20, 50, 100]; x0, xw, y0, rh = 120, 330, 30, 38
    X = lambda v: x0 + math.log10(v) / 31 * xw
    rows = []
    for r, d in enumerate(ds):
        n = 2 ** d - 1; sec = n / 1e6; rows.append(dict(d=d, n=n, seconds=sec, rules=3 ** d - 2 ** (d + 1) + 1))
        y = y0 + r * rh
        lab = f'{n:,}' if n < 1e7 else f'{n / 10 ** int(math.log10(n)):.1f} × 10<tspan dy="-6" style="font-size:.75em">{int(math.log10(n))}</tspan>'
        if sec < 1: tm = 'under a second'
        elif sec < 1.5: tm = 'about a second'
        elif sec < 120: tm = f'about {sec:.0f} seconds'
        elif sec < 3.2e7 * 2: tm = f'about {sec / 86400:.0f} days'
        else: tm = f'about {sec / 3.156e7:.0e} years'.replace('e+', ' × 10^')
        if 'years' in tm:
            yrs = sec / 3.156e7; e = int(math.floor(math.log10(yrs))); m = yrs / 10 ** e
            tm = f'about {m:.0f} × 10<tspan dy="-6" style="font-size:.75em">{e}</tspan><tspan dy="6"> years</tspan>' if e > 4 else f'about {yrs:,.0f} years'
        cls = ['p-teal', 'p-blue', 'p-gold', 'p-orange', 'p-rose'][r]
        g += f'<g class="f {cls}">' + text(x0 - 10, y + 20, f'{d} items' + (' (our shop)' if d == 5 else ''), 'sm', 'end', ' style="font-weight:700"')
        g += f'<rect class="pd" x="{x0}" y="{y + 5}" width="{f(max(X(n) - x0, 4))}" height="22" rx="4"/>' + bold(max(X(n), x0 + 4) + 8, y + 21, lab, 'sm pt')
        g += text(W - 6, y + 21, tm, 'sm', 'end') + '</g>'
    g += text(x0, y0 - 12, 'non-empty itemsets 2<tspan dy="-6" style="font-size:.75em">d</tspan><tspan dy="6"> − 1 (log scale)</tspan>', 'sm') + text(W - 6, y0 - 12, 'at a million counts per second', 'sm', 'end')
    NUM['explosion'] = rows
    OUT['explosion'] = svg((W, H), 'Bar chart on a logarithmic scale of the number of non-empty itemsets, 2 to the d minus 1, for d items, and the time to count them all at a million itemsets per second. 5 items: 31, under a second. 10 items: 1,023. 20 items: 1,048,575, about a second. 50 items: about 1.1 times 10 to the 15, about 36 years. 100 items: about 1.3 times 10 to the 30, about 4 times 10 to the 16 years.', g)

# ================================================================== 7. the Apriori principle on the 31-itemset lattice
def principle():
    W, H = 640, 300; g = ''
    lv = [list(combinations(SHOP_ITEMS, k)) for k in range(1, 6)]
    bad = ('Eggs', 'Salsa'); good = ('Bread', 'Milk')
    pos = {}
    ys = [30, 92, 160, 226, 278]
    for k, L in enumerate(lv):
        n = len(L); span = 560 if n == 10 else (420 if n == 5 else 0); step = span / max(n - 1, 1)
        for i, s in enumerate(L): pos[s] = (320 - span / 2 + i * step, ys[k])
    sup = lambda s: set(bad) <= set(s); sub = lambda s: set(s) <= set(good)
    edges_bg, edges_bad, edges_good = '', '', ''
    for k in range(4):
        for s in lv[k]:
            for t in lv[k + 1]:
                if set(s) <= set(t):
                    (x1, y1), (x2, y2) = pos[s], pos[t]
                    seg = f'<line x1="{f(x1)}" y1="{f(y1 + 11)}" x2="{f(x2)}" y2="{f(y2 - 11)}"/>'
                    if sup(s) and sup(t): edges_bad += seg
                    elif sub(s) and sub(t): edges_good += seg
                    else: edges_bg += seg
    g += f'<g style="stroke:var(--line);stroke-width:.9;opacity:.8">{edges_bg}</g>'
    g += f'<g class="f p-green"><g class="ps" style="stroke-width:2.4">{edges_good}</g></g>'
    nodes_bg, nodes_bad, nodes_good = '', '', ''
    for s, (x, y) in pos.items():
        lab = ''.join(INI[i] for i in s); w = 14 + 9 * len(s)
        if s == bad: nodes_bad = f'<rect class="pd" x="{f(x - w / 2)}" y="{y - 11}" width="{w}" height="22" rx="6"/><text class="sm" x="{f(x)}" y="{y + 4.5}" text-anchor="middle" style="fill:var(--surface);font-weight:700">{lab}</text>' + nodes_bad
        elif sup(s): nodes_bad += f'<rect x="{f(x - w / 2)}" y="{y - 11}" width="{w}" height="22" rx="6" style="fill:var(--sunk);stroke:var(--pc);stroke-width:1.4;stroke-dasharray:4 3"/>' + text(x, y + 4.5, lab, 'sm pt', 'middle', ' style="text-decoration:line-through"')
        elif sub(s): nodes_good += f'<rect class="pf" x="{f(x - w / 2)}" y="{y - 11}" width="{w}" height="22" rx="6" style="stroke-width:2"/>' + bold(x, y + 4.5, lab, 'sm pt', 'middle')
        else: nodes_bg += f'<rect x="{f(x - w / 2)}" y="{y - 11}" width="{w}" height="22" rx="6" style="fill:var(--surface);stroke:var(--ink-2);stroke-width:1"/>' + text(x, y + 4.5, lab, 'sm', 'middle')
    g += nodes_bg
    g += f'<g class="f p-rose"><g class="ps" style="stroke-width:2.2;stroke-dasharray:5 3">{edges_bad}</g>{nodes_bad}</g>'
    g += f'<g class="f p-green">{nodes_good}</g>'
    for k, y in enumerate(ys): g += text(4, y + 4, f'{k + 1}', 'sm', None, ' style="font-weight:700;fill:var(--ink-2)"')
    g += text(636, 14, 'B Bread · M Milk · E Eggs · C Chips · S Salsa', 'sm', 'end')
    NUM['principle'] = dict(nodes=len(pos), supersets=sum(sup(s) for s in pos) - 1)
    assert NUM['principle'] == dict(nodes=31, supersets=7)
    OUT['principle'] = svg((W, H), 'The lattice of all 31 itemsets of the five items, one row per size from 1 to 5, each joined to the sets one item larger that contain it. Items are abbreviated B Bread, M Milk, E Eggs, C Chips, S Salsa. The pair ES (Eggs and Salsa) is in only one basket, so it is not frequent at a minimum support of 0.3; it and the 7 larger sets that contain it are crossed out in red without being counted. In green, the frequent pair BM and its subsets B and M, which must be frequent too.', g, 'fig big xl')

# ================================================================== 8. the algorithm as a flowchart (the deck's slide 78, redrawn)
def algo():
    W, H = 640, 260; g = ''
    def box(x, y, w, h, cls, icn, t, lines):
        o = f'<g class="{cls}"><rect class="pf" x="{x}" y="{y}" width="{w}" height="{h}" rx="12" style="stroke-width:1.6"/>'
        o += (licon(icn, x + 10, y + 9, 20) if icn else '') + bold(x + (36 if icn else 12), y + 25, t, 'pt h')
        o += ''.join(text(x + 12, y + 46 + 16 * i, s, 'sm') for i, s in enumerate(lines)) + '</g>'
        return o
    g += '<g class="f">' + box(6, 8, 186, 84, 'p-slate', 'data', '1  Count items', ['one pass over the data;', 'keep items with support ≥ s<tspan dy="3" style="font-size:.75em">min</tspan>']) + '</g>'
    g += '<g class="f">' + f'<g class="p-slate">{arrow(194, 50, 222, 50, "ps", 2)}</g>' + box(224, 8, 186, 84, 'p-blue', 'split', '2  Join', ['combine frequent k-sets', 'into (k + 1)-item candidates']) + '</g>'
    g += '<g class="f">' + f'<g class="p-slate">{arrow(412, 50, 440, 50, "ps", 2)}</g>' + box(442, 8, 192, 84, 'p-purple', 'funnel', '3  Prune', ['drop a candidate if any', 'k-subset is not frequent']) + '</g>'
    g += '<g class="f">' + f'<g class="p-slate">{arrow(538, 94, 538, 122, "ps", 2)}</g>' + box(442, 124, 192, 84, 'p-teal', 'bars', '4  Count', ['one pass: support of the', 'survivors; keep frequent ones']) + '</g>'
    g += ('<g class="f"><g class="p-gold"><path class="ps" d="M440,166 H317 V96" style="stroke-width:2;fill:none"/><path class="pd" d="M317,94 l-6,10 h12 z"/>'
          + bold(330, 160, 'any frequent?', 'sm pt') + bold(330, 186, 'repeat with k + 1', 'sm pt') + '</g></g>')
    g += ('<g class="f">' + f'<g class="p-slate"><path class="ps" d="M538,210 V218 H230" style="stroke-width:2;fill:none"/><path class="pd" d="M222,218 l10,-6 v12 z"/></g>'
          + bold(470, 236, 'none left', 'sm', 'end') + box(6, 176, 214, 80, 'p-green', 'flow', '5  Rules', ['split each frequent itemset; keep', 'rules with confidence ≥ c<tspan dy="3" style="font-size:.75em">min</tspan>']) + '</g>')
    OUT['algo'] = svg((W, H), 'Flowchart of the Apriori algorithm. 1 Count items: one pass over the data, keep the items whose support reaches the minimum. 2 Join: combine frequent k-itemsets into candidates with k + 1 items. 3 Prune: drop a candidate if any of its k-item subsets is not frequent. 4 Count: one pass over the data to count the surviving candidates, keep the frequent ones. If any are frequent, repeat from step 2 with k + 1. When none are left, 5 Rules: split each frequent itemset into rules and keep those with enough confidence.', g)

# ================================================================== 9. the worked run on the shop, level by level
def run():
    W, H = 640, 300; g = ''
    cols = [(6, 'Level 1', 'p-blue'), (176, 'Level 2', 'p-teal'), (420, 'Level 3', 'p-purple')]
    def tag(x, y, s, n, ok, w=150, cls='p-blue'):
        lab = ' '.join(INI[i] for i in s) if len(s) > 1 else s[0]
        lab = '{' + ', '.join(INI[i] for i in s) + '}' if len(s) > 1 else s[0]
        if ok: return f'<g class="{cls}"><rect class="pf" x="{x}" y="{y}" width="{w}" height="20" rx="5" style="stroke-width:1.4"/>' + bold(x + 8, y + 14.5, lab, 'sm') + bold(x + w - 8, y + 14.5, str(n), 'sm pt', 'end') + '</g>'
        return f'<g><rect x="{x}" y="{y}" width="{w}" height="20" rx="5" style="fill:var(--sunk);stroke:var(--line)"/>' + text(x + 8, y + 14.5, lab, 'sm', None, ' style="fill:var(--ink-2)"') + text(x + w - 8, y + 14.5, f'{n}  ✗', 'sm', 'end', ' style="fill:var(--ink-2)"') + '</g>'
    # level 1
    x, t, cls = cols[0]; o = bold(x, 18, t, 'h') + text(x, 36, '5 counted, 5 frequent', 'sm')
    for r, it in enumerate(sorted(SHOP_ITEMS, key=lambda i: -one[i])): o += tag(x, 46 + r * 24, (it,), one[it], True, 150, cls)
    g += f'<g class="f">{o}</g>'
    # level 2
    x, t, cls = cols[1]; L = L3[1]['counted']; o = bold(x, 18, t, 'h') + text(x, 36, f'{len(L)} counted, {len(L3[1]["keep"])} frequent', 'sm')
    for r, (s, n) in enumerate(sorted(L.items(), key=lambda t: -t[1])): o += tag(x, 46 + r * 24, s, n, n >= 3, 150, cls)
    g += f'<g class="f">{o}</g>'
    # level 3
    x, t, cls = cols[2]; L = L3[2]['counted']; o = bold(x, 18, t, 'h') + text(x, 36, '10 possible triples, 1 candidate', 'sm')
    (s, n), = L.items()
    o += tag(x, 46, s, n, False, 210) + text(x, 84, '{B, M, C}: its pairs BM, BC, MC', 'sm') + text(x, 100, 'are all frequent, so it is counted:', 'sm') + text(x, 116, 'only 2 baskets, not frequent.', 'sm')
    o += text(x, 144, 'The other 9 triples each contain a', 'sm') + text(x, 160, 'rare pair, such as {E, S}: pruned', 'sm') + text(x, 176, 'without counting.', 'sm')
    g += f'<g class="f">{o}</g>'
    g += f'<g class="f p-gold"><rect class="pf" x="{x}" y="196" width="214" height="96" rx="10"/>' + bold(x + 12, 218, 'Stop: no candidates left', 'sm pt') + text(x + 12, 240, f'counted {c3} itemsets of 31', 'sm') + text(x + 12, 258, f'found {len(F3)} frequent ones', 'sm') + text(x + 12, 276, 'minimum support 0.3 = 3 baskets', 'sm') + '</g>'
    OUT['run'] = svg((W, H), f'The worked run on the ten baskets with minimum support 0.3, that is 3 baskets. Level 1: all 5 items counted and frequent, Bread 8, Milk 7, Chips 5, Eggs 4, Salsa 4. Level 2: all 10 pairs counted; BM 6, BE 4, CS 4, BC 3 and MC 3 are frequent; ME, BS and MS (2 each) and EC and ES (1 each) are not. Level 3: of the 10 triples only BMC has all its pairs frequent; it is counted and found in only 2 baskets. Stop: {c3} itemsets counted of 31, {len(F3)} frequent.', g)

# ================================================================== 10. rules from the frequent pairs: confidence against lift
def rules():
    W, H = 640, 290; g = ''
    rs = []
    for s in F3:
        if len(s) < 2: continue
        for a in s:
            b = [i for i in s if i != a]; sp, c, l = metrics(SHOP, [a], b); rs.append((a, b[0], sp, c, l))
    assert len(rs) == 10
    x0, x1, y0, y1 = 70, 600, 250, 24
    X = lambda c: x0 + (c - .3) / .75 * (x1 - x0); Y = lambda l: y0 - (l - .6) / 1.5 * (y0 - y1)
    for v in (.4, .6, .8, 1.0): g += f'<line x1="{f(X(v))}" y1="{y1}" x2="{f(X(v))}" y2="{y0}" style="stroke:var(--line)"/>' + text(X(v), y0 + 16, f'{v:.1f}', 'sm', 'middle')
    for v in (.75, 1, 1.5, 2): g += f'<line x1="{x0}" y1="{f(Y(v))}" x2="{x1}" y2="{f(Y(v))}" style="stroke:var(--line)"/>' + text(x0 - 6, Y(v) + 4, f'{v:g}', 'sm', 'end')
    g += f'<g class="p-slate"><line class="ps" x1="{x0}" y1="{f(Y(1))}" x2="{x1}" y2="{f(Y(1))}" style="stroke-width:1.6"/>' + text(x0 + 6, Y(1) - 6, 'lift 1: no better than chance', 'sm pt') + '</g>'
    g += f'<g class="p-gold"><line class="ps" x1="{f(X(.6))}" y1="{y1}" x2="{f(X(.6))}" y2="{y0}" style="stroke-width:1.6;stroke-dasharray:6 4"/>' + text(X(.6) + 5, y1 + 10, 'min confidence 0.6', 'sm pt') + '</g>'
    g += text((x0 + x1) / 2, H - 4, 'confidence', 'sm', 'middle') + f'<text class="sm" x="16" y="{(y0 + y1) / 2}" text-anchor="middle" transform="rotate(-90 16 {(y0 + y1) / 2})">lift</text>'
    off = {('Salsa', 'Chips'): (8, 4), ('Chips', 'Salsa'): (8, 4), ('Milk', 'Bread'): (-8, -8), ('Bread', 'Milk'): (-8, -8), ('Eggs', 'Bread'): (8, -6),
           ('Bread', 'Eggs'): (8, 14), ('Chips', 'Bread'): (8, 14), ('Bread', 'Chips'): (8, 4), ('Chips', 'Milk'): (8, -6), ('Milk', 'Chips'): (8, 4)}
    for a, b, sp, c, l in rs:
        cls = 'p-green' if l > 1.1 else ('p-rose' if l < .95 else 'p-slate'); ok = c >= .6 - 1e-9
        dx, dy = off[(a, b)]
        g += f'<g class="{cls}"><circle class="{"pd" if ok else "pf"}" cx="{f(X(c))}" cy="{f(Y(l))}" r="6" style="stroke-width:2"/>' + text(X(c) + dx, Y(l) + dy, f'{INI[a]} → {INI[b]}', 'sm pt', 'end' if dx < 0 else None, ' style="font-weight:700"') + '</g>'
    NUM['rules'] = [dict(rule=f'{a}->{b}', supp=sp, conf=c, lift=l) for a, b, sp, c, l in sorted(rs, key=lambda t: -t[3])]
    OUT['rules'] = svg((W, H), 'Scatter plot of the ten rules made from the five frequent pairs, confidence on the horizontal axis and lift on the vertical axis. Above the lift-1 line, in green: Salsa then Chips (confidence 1.00, lift 2.00), Chips then Salsa (0.80, 2.00), Eggs then Bread (1.00, 1.25), Bread then Eggs (0.50, 1.25). Near the line, in gray: Milk then Bread (0.86, 1.07) and Bread then Milk (0.75, 1.07). Below it, in red: Chips then Milk (0.60, 0.86), Milk then Chips (0.43, 0.86), Chips then Bread (0.60, 0.75), Bread then Chips (0.38, 0.75). A dashed line marks the minimum confidence 0.6; filled dots pass it.', g)

# ================================================================== 11. beyond Apriori: the FP-tree and Eclat's tid-lists
def beyond():
    W, H = 640, 300; g = ''
    order = sorted(SHOP_ITEMS, key=lambda i: (-one[i], SHOP_ITEMS.index(i)))
    assert order == ['Bread', 'Milk', 'Chips', 'Eggs', 'Salsa']
    root = {'n': 0, 'kids': {}}
    for b in SHOP:
        node = root
        for it in [i for i in order if i in b]:
            node = node['kids'].setdefault(it, {'n': 0, 'kids': {}, 'it': it}); node['n'] += 1
    def leaves(nd): return 1 if not nd['kids'] else sum(leaves(k) for k in nd['kids'].values())
    nodes, edges = [], []
    def lay(nd, depth, x_lo, x_hi, parent):
        x = (x_lo + x_hi) / 2; y = 36 + depth * 50
        if parent is not None: edges.append((parent, (x, y)))
        if depth: nodes.append((x, y, nd['it'], nd['n']))
        tot = leaves(nd); lo = x_lo
        for k in nd['kids'].values():
            w = (x_hi - x_lo) * leaves(k) / tot; lay(k, depth + 1, lo, lo + w, (x, y)); lo += w
    lay(root, 0, 6, 396, None)
    NUM['fptree'] = dict(nodes=len(nodes), order=order, entries=sum(len(b) for b in SHOP))
    assert NUM['fptree']['nodes'] == 14 and NUM['fptree']['entries'] == 28
    g += bold(6, 16, 'FP-growth: the baskets as one prefix tree', 'h')
    g += ''.join(f'<line x1="{f(a[0])}" y1="{f(a[1] + 11)}" x2="{f(b[0])}" y2="{f(b[1] - 11)}" style="stroke:var(--ink-2);stroke-width:1.3"/>' for a, b in edges)
    g += f'<circle cx="{f(edges[0][0][0])}" cy="36" r="9" style="fill:var(--sunk);stroke:var(--ink-2)"/>' + text(edges[0][0][0] + 14, 40, 'root', 'sm')
    for x, y, it, n in nodes:
        g += f'<g class="{COL[it]}"><rect class="pf" x="{f(x - 23)}" y="{y - 11}" width="46" height="22" rx="11" style="stroke-width:1.6"/>' + bold(x, y + 4.5, f'{INI[it]}:{n}', 'sm', 'middle') + '</g>'
    g += text(6, 292, 'Each basket is a path, items sorted by count (B M C E S); shared starts share nodes.', 'sm')
    # Eclat: vertical tid-lists
    x0 = 420
    tid = {i: [r + 1 for r, b in enumerate(SHOP) if i in b] for i in SHOP_ITEMS}
    both = sorted(set(tid['Chips']) & set(tid['Salsa']))
    assert both == [2, 3, 4, 8]
    NUM['eclat'] = dict(chips=tid['Chips'], salsa=tid['Salsa'], both=both)
    o = f'<g class="f"><rect x="{x0 - 6}" y="2" width="226" height="272" rx="10" style="fill:var(--sunk);stroke:var(--line)"/>' + bold(x0 + 4, 24, 'Eclat: a list of baskets per item', 'sm')
    for r, it in enumerate(SHOP_ITEMS):
        o += f'<g class="{COL[it]}">' + bold(x0 + 4, 54 + r * 24, it, 'sm pt') + '</g>' + text(x0 + 56, 54 + r * 24, ', '.join(map(str, tid[it])), 'sm')
    o += text(x0 + 4, 188, 'Support of {Chips, Salsa}: intersect', 'sm') + text(x0 + 4, 206, 'the two lists, no pass over the data.', 'sm')
    o += f'<g class="p-teal">' + bold(x0 + 4, 234, '{2, 3, 4, 5, 8} ∩ {2, 3, 4, 8}', 'sm pt') + bold(x0 + 4, 256, f'= {{{", ".join(map(str, both))}}}: support {len(both) / 10:.1f}', 'sm pt') + '</g></g>'
    g += o
    OUT['beyond'] = svg((W, H), f'Left: the FP-tree of the ten baskets. Items are sorted by count, Bread 8, Milk 7, Chips 5, Eggs 4, Salsa 4, and each basket is inserted as a path from the root, so baskets that start the same way share nodes. Each node shows an item and how many baskets pass through it; the tree has {len(nodes)} nodes, starting with B:8, then M:6 below it. Right: Eclat stores for each item the list of baskets that contain it: Chips 2, 3, 4, 5, 8 and Salsa 2, 3, 4, 8. Intersecting the two lists gives 2, 3, 4, 8, so the support of Chips and Salsa together is 0.4.', g)

for fn in (uses, baskets, support_fig, conf_fig, lift_fig, explosion, principle, algo, run, rules, beyond): fn()
OUT['_num'] = NUM
json.dump(OUT, open(os.path.join(HERE, 'fig55.json'), 'w'), indent=0, default=float)
for k in ('shop', 'deck', 'lift', 'explosion', 'rules', 'fptree'): print(k, NUM[k])
print({k: len(v) for k, v in OUT.items() if k != '_num'})
